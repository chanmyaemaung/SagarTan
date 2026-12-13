// Speaker embeddings with WeSpeaker ResNet34 (voxceleb, large-margin fine-tuned), ported to Accelerate.
// Architecture and feature extraction follow pyannote.audio's WeSpeakerResNet34
// (pyannote/audio, MIT License, Copyright (c) 2020 CNRS) and wespeaker's ResNet
// (wenet-e2e/wespeaker, Apache License 2.0). Weights: pyannote/wespeaker-voxceleb-resnet34-LM,
// CC BY 4.0, trained by the WeSpeaker team. See ThirdPartyNotices.md.

import Accelerate
import Foundation

/// Turns 16 kHz speech into 256-dim voice fingerprints: close vectors (by cosine) mean the same voice,
/// whatever the language. Stateless after loading, so it is safe to share across threads.
nonisolated final class SpeakerEmbedder: @unchecked Sendable {
    /// The weights ship inside the app (Resources), fetched at build time by scripts/fetch-speaker-model.sh.
    static var bundledURL: URL? { Bundle.main.url(forResource: "wespeaker-resnet34", withExtension: "bin") }
    static let dimension = 256
    /// Time between columns of the final feature map: 10 ms frames, halved three times.
    static let mapFrameSeconds = 0.08

    /// A 2-D convolution with its batch norm folded in, weights as Cout × (Cin·k·k).
    struct Conv {
        let weight: [Float]
        let bias: [Float]
        let inChannels: Int
        let outChannels: Int
        let kernel: Int
        let stride: Int
    }

    private struct Block {
        let conv1: Conv
        let conv2: Conv
        let shortcut: Conv?
    }

    private let stem: Conv
    private let blocks: [Block]
    private let projection: [Float]  // 256 × 5120
    private let projectionBias: [Float]
    private let poolInputs: Int      // channels × frequency rows of the last layer: 256 × 10

    /// Loads the weights from a PyTorch checkpoint (`pytorch_model.bin` of the Hugging Face repo).
    init(url: URL) throws {
        let checkpoint = try TorchCheckpoint(url: url)

        func conv(_ name: String, _ bn: String, stride: Int) throws -> Conv {
            let w = try checkpoint.tensor("\(name).weight")
            guard w.shape.count == 4 else { throw TorchCheckpoint.LoadError.missing("\(name).weight (4-D)") }
            let gamma = try checkpoint.tensor("\(bn).weight").values
            let beta = try checkpoint.tensor("\(bn).bias").values
            let mean = try checkpoint.tensor("\(bn).running_mean").values
            let variance = try checkpoint.tensor("\(bn).running_var").values
            let out = w.shape[0], perOut = w.values.count / out
            var weight = w.values
            var bias = [Float](repeating: 0, count: out)
            for o in 0..<out {
                let scale = gamma[o] / (variance[o] + 1e-5).squareRoot()
                for i in 0..<perOut { weight[o * perOut + i] *= scale }
                bias[o] = beta[o] - mean[o] * scale
            }
            return Conv(weight: weight, bias: bias, inChannels: w.shape[1], outChannels: out,
                        kernel: w.shape[2], stride: stride)
        }

        stem = try conv("resnet.conv1", "resnet.bn1", stride: 1)
        var blocks: [Block] = []
        for (layer, count) in [3, 4, 6, 3].enumerated() {
            for index in 0..<count {
                let prefix = "resnet.layer\(layer + 1).\(index)"
                let stride = layer > 0 && index == 0 ? 2 : 1
                let shortcut = checkpoint.names.contains("\(prefix).shortcut.0.weight")
                    ? try conv("\(prefix).shortcut.0", "\(prefix).shortcut.1", stride: stride) : nil
                blocks.append(Block(conv1: try conv("\(prefix).conv1", "\(prefix).bn1", stride: stride),
                                    conv2: try conv("\(prefix).conv2", "\(prefix).bn2", stride: 1),
                                    shortcut: shortcut))
            }
        }
        self.blocks = blocks
        let seg = try checkpoint.tensor("resnet.seg_1.weight")
        guard seg.shape == [Self.dimension, 2 * 256 * 10] else { throw TorchCheckpoint.LoadError.missing("resnet.seg_1 (256×5120)") }
        projection = seg.values
        projectionBias = try checkpoint.tensor("resnet.seg_1.bias").values
        poolInputs = 256 * 10
    }

    // MARK: Feature map

    /// The last ResNet layer's output for a stretch of speech: 2560 rows (channel × frequency) by `frames`
    /// columns, one per 80 ms. Pool any range of columns into an embedding with `embedding(_:frames:)`.
    struct FeatureMap {
        let rows: Int
        let frames: Int
        let values: [Float]
    }

    /// Runs the network once over `samples` (16 kHz). Needs at least 0.2 s.
    func featureMap(_ samples: [Float]) -> FeatureMap? {
        let (frames, features) = Fbank.compute(samples)
        guard frames >= 16 else { return nil }
        // Fbank is frames × 80; the network wants one channel of 80 (frequency) × frames (time).
        var x = [Float](repeating: 0, count: features.count)
        vDSP_mtrans(features, 1, &x, 1, vDSP_Length(Fbank.bins), vDSP_Length(frames))
        var height = Fbank.bins, width = frames

        (x, height, width) = apply(stem, x, height, width)
        relu(&x)
        for block in blocks {
            var (y, h, w) = apply(block.conv1, x, height, width)
            relu(&y)
            (y, h, w) = apply(block.conv2, y, h, w)
            let residual = block.shortcut.map { apply($0, x, height, width).0 } ?? x
            vDSP_vadd(y, 1, residual, 1, &y, 1, vDSP_Length(y.count))
            relu(&y)
            (x, height, width) = (y, h, w)
        }
        return FeatureMap(rows: x.count / width, frames: width, values: x)
    }

    /// Statistics pooling (mean and standard deviation over time) of `frames`, then the projection.
    func embedding(_ map: FeatureMap, frames range: Range<Int>) -> [Float] {
        let lo = max(0, range.lowerBound), hi = min(map.frames, range.upperBound)
        let n = max(hi - lo, 1)
        var stats = [Float](repeating: 0, count: 2 * map.rows)
        map.values.withUnsafeBufferPointer { values in
            for r in 0..<map.rows {
                let row = values.baseAddress! + r * map.frames + lo
                var mean: Float = 0
                vDSP_meanv(row, 1, &mean, vDSP_Length(n))
                var sumSquares: Float = 0
                var negMean = -mean
                var centered = [Float](repeating: 0, count: n)
                vDSP_vsadd(row, 1, &negMean, &centered, 1, vDSP_Length(n))
                vDSP_svesq(centered, 1, &sumSquares, vDSP_Length(n))
                // torch.var is unbiased; pyannote adds 1e-7 before the square root.
                stats[r] = mean
                stats[map.rows + r] = (sumSquares / Float(max(n - 1, 1)) + 1e-7).squareRoot()
            }
        }
        var out = [Float](repeating: 0, count: Self.dimension)
        vDSP_mmul(projection, 1, stats, 1, &out, 1, vDSP_Length(Self.dimension), 1, vDSP_Length(stats.count))
        vDSP_vadd(out, 1, projectionBias, 1, &out, 1, vDSP_Length(Self.dimension))
        return out
    }

    /// One embedding for all of `samples`.
    func embed(_ samples: [Float]) -> [Float]? {
        guard let map = featureMap(samples) else { return nil }
        return embedding(map, frames: 0..<map.frames)
    }

    // MARK: Layers

    private func relu(_ x: inout [Float]) {
        var zero: Float = 0
        vDSP_vthr(x, 1, &zero, &x, 1, vDSP_Length(x.count))
    }

    /// Convolution (padding k/2) as im2col + matrix multiply, in bands of output rows so the column
    /// buffer stays a few MB however long the audio is.
    func apply(_ conv: Conv, _ input: [Float], _ height: Int, _ width: Int) -> ([Float], Int, Int) {
        let k = conv.kernel, s = conv.stride, pad = k / 2
        let outH = (height + 2 * pad - k) / s + 1, outW = (width + 2 * pad - k) / s + 1
        let depth = conv.inChannels * k * k
        let rowsPerBand = max(1, min(outH, (1 << 21) / max(depth * outW, 1)))
        var output = [Float](repeating: 0, count: conv.outChannels * outH * outW)
        var columns = [Float](repeating: 0, count: depth * rowsPerBand * outW)
        var product = [Float](repeating: 0, count: conv.outChannels * rowsPerBand * outW)

        input.withUnsafeBufferPointer { src in
            for band in stride(from: 0, to: outH, by: rowsPerBand) {
                let rows = min(rowsPerBand, outH - band), span = rows * outW
                columns.withUnsafeMutableBufferPointer { cols in
                    var r = 0
                    for c in 0..<conv.inChannels {
                        let plane = src.baseAddress! + c * height * width
                        for kh in 0..<k {
                            for kw in 0..<k {
                                let dst = cols.baseAddress! + r * span
                                for oh in 0..<rows {
                                    let line = dst + oh * outW
                                    let ih = (band + oh) * s + kh - pad
                                    guard ih >= 0, ih < height else {
                                        line.update(repeating: 0, count: outW)
                                        continue
                                    }
                                    let srcRow = plane + ih * width
                                    for ow in 0..<outW {
                                        let iw = ow * s + kw - pad
                                        line[ow] = iw >= 0 && iw < width ? srcRow[iw] : 0
                                    }
                                }
                                r += 1
                            }
                        }
                    }
                }
                vDSP_mmul(conv.weight, 1, columns, 1, &product, 1,
                          vDSP_Length(conv.outChannels), vDSP_Length(span), vDSP_Length(depth))
                product.withUnsafeBufferPointer { prod in
                    output.withUnsafeMutableBufferPointer { out in
                        for o in 0..<conv.outChannels {
                            var bias = conv.bias[o]
                            vDSP_vsadd(prod.baseAddress! + o * span, 1, &bias,
                                       out.baseAddress! + o * outH * outW + band * outW, 1, vDSP_Length(span))
                        }
                    }
                }
            }
        }
        return (output, outH, outW)
    }
}

/// Kaldi-compatible log mel filterbank, as torchaudio.compliance.kaldi.fbank computes it for pyannote:
/// 25 ms Hamming frames every 10 ms (snip edges), DC removal, 0.97 pre-emphasis, 512-point power
/// spectrum, 80 triangular bins on the Kaldi mel scale from 20 Hz to 8 kHz, natural log, then the
/// mean of each bin over the utterance subtracted. Samples are scaled to 16-bit range first.
nonisolated enum Fbank {
    static let bins = 80
    static let frameLength = 400
    static let frameShift = 160
    static let fftSize = 512
    static let spectrumBins = fftSize / 2 + 1

    /// Real DFT basis (frameLength × spectrumBins), window folded in; zero padding needs no rows.
    private static let basis: (cos: [Float], sin: [Float]) = {
        let n = frameLength, f = spectrumBins
        var cosB = [Float](repeating: 0, count: n * f), sinB = cosB
        for i in 0..<n {
            let w = 0.54 - 0.46 * cos(2 * Double.pi * Double(i) / Double(n - 1))
            for k in 0..<f {
                let angle = 2 * Double.pi * Double(i * k % fftSize) / Double(fftSize)
                cosB[i * f + k] = Float(w * cos(angle))
                sinB[i * f + k] = Float(w * sin(angle))
            }
        }
        return (cosB, sinB)
    }()

    /// spectrumBins × bins; the Nyquist row stays zero, as in torchaudio.
    private static let melBank: [Float] = {
        func mel(_ hz: Double) -> Double { 1127 * log(1 + hz / 700) }
        let low = mel(20), high = mel(8000), delta = (high - low) / Double(bins + 1)
        var bank = [Float](repeating: 0, count: spectrumBins * bins)
        for b in 0..<bins {
            let left = low + Double(b) * delta, center = left + delta, right = center + delta
            for k in 0..<fftSize / 2 {
                let m = mel(Double(k) * 16_000 / Double(fftSize))
                let weight = max(0, min((m - left) / (center - left), (right - m) / (right - center)))
                bank[k * bins + b] = Float(weight)
            }
        }
        return bank
    }()

    /// Returns (frames, frames × 80 row-major).
    static func compute(_ samples: [Float]) -> (frames: Int, features: [Float]) {
        guard samples.count >= frameLength else { return (0, []) }
        let frames = 1 + (samples.count - frameLength) / frameShift
        var matrix = [Float](repeating: 0, count: frames * frameLength)
        samples.withUnsafeBufferPointer { src in
            matrix.withUnsafeMutableBufferPointer { dst in
                for t in 0..<frames {
                    let frame = dst.baseAddress! + t * frameLength
                    var scale: Float = 32_768
                    vDSP_vsmul(src.baseAddress! + t * frameShift, 1, &scale, frame, 1, vDSP_Length(frameLength))
                    var mean: Float = 0
                    vDSP_meanv(frame, 1, &mean, vDSP_Length(frameLength))
                    mean = -mean
                    vDSP_vsadd(frame, 1, &mean, frame, 1, vDSP_Length(frameLength))
                    // Pre-emphasis, back to front; the first sample uses itself as its predecessor.
                    for i in stride(from: frameLength - 1, to: 0, by: -1) { frame[i] -= 0.97 * frame[i - 1] }
                    frame[0] -= 0.97 * frame[0]
                }
            }
        }
        let f = spectrumBins
        var re = [Float](repeating: 0, count: frames * f), im = re
        vDSP_mmul(matrix, 1, basis.cos, 1, &re, 1, vDSP_Length(frames), vDSP_Length(f), vDSP_Length(frameLength))
        vDSP_mmul(matrix, 1, basis.sin, 1, &im, 1, vDSP_Length(frames), vDSP_Length(f), vDSP_Length(frameLength))
        var power = [Float](repeating: 0, count: frames * f)
        vDSP_vmma(re, 1, re, 1, im, 1, im, 1, &power, 1, vDSP_Length(power.count))

        var features = [Float](repeating: 0, count: frames * bins)
        vDSP_mmul(power, 1, melBank, 1, &features, 1, vDSP_Length(frames), vDSP_Length(bins), vDSP_Length(f))
        var floor = Float.ulpOfOne, ceiling = Float.greatestFiniteMagnitude
        vDSP_vclip(features, 1, &floor, &ceiling, &features, 1, vDSP_Length(features.count))
        var count = Int32(features.count)
        vvlogf(&features, features, &count)

        // Cepstral mean normalisation over the whole stretch.
        for b in 0..<bins {
            var mean: Float = 0
            features.withUnsafeMutableBufferPointer { p in
                vDSP_meanv(p.baseAddress! + b, vDSP_Stride(bins), &mean, vDSP_Length(frames))
                mean = -mean
                vDSP_vsadd(p.baseAddress! + b, vDSP_Stride(bins), &mean, p.baseAddress! + b, vDSP_Stride(bins),
                           vDSP_Length(frames))
            }
        }
        return (frames, features)
    }
}
