// Speaker embeddings with CAM++ (WeSpeaker voxceleb, large-margin fine-tuned), ported to Accelerate.
// Architecture follows wespeaker's models/campplus.py (wenet-e2e/wespeaker, Apache License 2.0), itself
// from 3D-Speaker (modelscope/3D-Speaker, Apache License 2.0). Weights: Wespeaker/wespeaker-voxceleb-campplus-LM,
// Apache 2.0. See ThirdPartyNotices.md.

import Accelerate
import Foundation

/// CAM++: a small 2-D ResNet front end (FCM) over the fbank, then densely connected TDNN layers with
/// context-aware masking, statistics pooling and a 512-dim projection. Stateless after loading.
nonisolated final class CAMPPlusEmbedder: @unchecked Sendable {
    /// The weights ship inside the app (Resources), fetched at build time by scripts/fetch-speaker-model.sh.
    static var bundledURL: URL? { Bundle.main.url(forResource: "wespeaker-campplus", withExtension: "pt") }
    static let dimension = 512
    /// Time between columns of the feature map: 10 ms fbank frames, halved once by the first TDNN layer.
    static let mapFrameSeconds = 0.02

    /// Rows are output channels; weight is Cout × (Cin·kh·kw) with any batch norm after it folded in.
    private struct Conv {
        let weight: [Float]
        let bias: [Float]
        let inChannels: Int
        let outChannels: Int
        let kernel: Int
    }

    /// Batch norm as y = x·scale + shift.
    private struct Norm {
        let scale: [Float]
        let shift: [Float]
    }

    private struct ResBlock {
        let conv1: Conv, conv2: Conv
        let shortcut: Conv?
        let stride: Int  // along frequency only
    }

    private struct DenseLayer {
        let norm1: Norm          // on the layer's whole input, then ReLU
        let linear1: Conv        // 1×1 to 128 channels, norm2 folded in, then ReLU
        let local: Conv          // CAM: k=3 dilated conv to 32 channels
        let context1: Conv       // CAM: 128 → 64, ReLU
        let context2: Conv       // CAM: 64 → 32, sigmoid
        let dilation: Int
    }

    private struct Transit {
        let norm: Norm  // then ReLU
        let linear: Conv
    }

    private let stem: Conv
    private let resBlocks: [ResBlock]
    private let headOut: Conv
    private let tdnn: Conv
    private let blocks: [[DenseLayer]]
    private let transits: [Transit]
    private let outNorm: Norm
    private let dense: Conv  // 1024 → 512, the affine-free batch norm folded in

    init(url: URL) throws {
        let checkpoint = try TorchCheckpoint(url: url)
        func values(_ name: String) throws -> [Float] { try checkpoint.tensor(name).values }
        func norm(_ prefix: String, affine: Bool = true) throws -> Norm {
            let mean = try values("\(prefix).running_mean"), variance = try values("\(prefix).running_var")
            let gamma = affine ? try values("\(prefix).weight") : [Float](repeating: 1, count: mean.count)
            let beta = affine ? try values("\(prefix).bias") : [Float](repeating: 0, count: mean.count)
            var scale = [Float](repeating: 0, count: mean.count), shift = scale
            for i in mean.indices {
                scale[i] = gamma[i] / (variance[i] + 1e-5).squareRoot()
                shift[i] = beta[i] - mean[i] * scale[i]
            }
            return Norm(scale: scale, shift: shift)
        }
        /// A conv, with an optional bias and an optional batch norm after it folded in.
        func conv(_ name: String, bias: Bool = false, then bn: Norm? = nil) throws -> Conv {
            let w = try checkpoint.tensor("\(name).weight")
            let out = w.shape[0], perOut = w.values.count / out
            var weight = w.values
            var b = bias ? try values("\(name).bias") : [Float](repeating: 0, count: out)
            if let bn {
                for o in 0..<out {
                    for i in 0..<perOut { weight[o * perOut + i] *= bn.scale[o] }
                    b[o] = b[o] * bn.scale[o] + bn.shift[o]
                }
            }
            return Conv(weight: weight, bias: b, inChannels: w.shape[1], outChannels: out, kernel: w.shape[2])
        }

        stem = try conv("head.conv1", then: norm("head.bn1"))
        var resBlocks: [ResBlock] = []
        for layer in 1...2 {
            for index in 0..<2 {
                let p = "head.layer\(layer).\(index)"
                let shortcut = checkpoint.names.contains("\(p).shortcut.0.weight")
                    ? try conv("\(p).shortcut.0", then: norm("\(p).shortcut.1")) : nil
                resBlocks.append(ResBlock(conv1: try conv("\(p).conv1", then: norm("\(p).bn1")),
                                          conv2: try conv("\(p).conv2", then: norm("\(p).bn2")),
                                          shortcut: shortcut, stride: index == 0 ? 2 : 1))
            }
        }
        self.resBlocks = resBlocks
        headOut = try conv("head.conv2", then: norm("head.bn2"))
        tdnn = try conv("xvector.tdnn.linear", then: norm("xvector.tdnn.nonlinear.batchnorm"))

        var blocks: [[DenseLayer]] = [], transits: [Transit] = []
        for (b, (count, dilation)) in [(12, 1), (24, 2), (16, 2)].enumerated() {
            var layers: [DenseLayer] = []
            for i in 1...count {
                let p = "xvector.block\(b + 1).tdnnd\(i)"
                layers.append(DenseLayer(
                    norm1: try norm("\(p).nonlinear1.batchnorm"),
                    linear1: try conv("\(p).linear1", then: norm("\(p).nonlinear2.batchnorm")),
                    local: try conv("\(p).cam_layer.linear_local"),
                    context1: try conv("\(p).cam_layer.linear1", bias: true),
                    context2: try conv("\(p).cam_layer.linear2", bias: true),
                    dilation: dilation))
            }
            blocks.append(layers)
            transits.append(Transit(norm: try norm("xvector.transit\(b + 1).nonlinear.batchnorm"),
                                    linear: try conv("xvector.transit\(b + 1).linear")))
        }
        self.blocks = blocks
        self.transits = transits
        outNorm = try norm("xvector.out_nonlinear.batchnorm")
        dense = try conv("xvector.dense.linear", then: norm("xvector.dense.nonlinear.batchnorm", affine: false))
        guard dense.outChannels == Self.dimension, dense.inChannels == 1024 else {
            throw TorchCheckpoint.LoadError.missing("xvector.dense (512×1024)")
        }
    }

    // MARK: Feature map

    /// The last layer before pooling: 512 rows by `frames` columns, one per 20 ms.
    struct FeatureMap {
        let rows: Int
        let frames: Int
        let values: [Float]
    }

    func featureMap(_ samples: [Float]) -> FeatureMap? {
        let (frames, features) = Fbank.compute(samples)
        guard frames >= 16 else { return nil }
        // Fbank is frames × 80; the front end wants one channel of 80 (frequency) × frames (time).
        var x = [Float](repeating: 0, count: features.count)
        vDSP_mtrans(features, 1, &x, 1, vDSP_Length(Fbank.bins), vDSP_Length(frames))
        var height = Fbank.bins
        let width = frames

        // FCM: strides only along frequency, so time keeps its 10 ms resolution.
        (x, height) = conv2d(stem, x, height, width, stride: 1)
        relu(&x)
        for block in resBlocks {
            var (y, h) = conv2d(block.conv1, x, height, width, stride: block.stride)
            relu(&y)
            (y, h) = conv2d(block.conv2, y, h, width, stride: 1)
            let residual = block.shortcut.map { conv2d($0, x, height, width, stride: block.stride).0 } ?? x
            vDSP_vadd(y, 1, residual, 1, &y, 1, vDSP_Length(y.count))
            relu(&y)
            (x, height) = (y, h)
        }
        (x, height) = conv2d(headOut, x, height, width, stride: 2)
        relu(&x)
        // channels × frequency rows become the TDNN's 320 input channels.
        var channels = headOut.outChannels * height
        var time: Int
        (x, time) = conv1d(tdnn, x, channels, width, dilation: 1, stride: 2)
        relu(&x)
        channels = tdnn.outChannels

        for (layers, transit) in zip(blocks, transits) {
            // Dense connections: every layer appends 32 channels to what came before.
            var stack = x
            stack.reserveCapacity((channels + layers.count * 32) * time)
            for layer in layers {
                stack += denseLayer(layer, stack, channels, time)
                channels += layer.local.outChannels
            }
            var y = normalizedReLU(transit.norm, stack, channels, time)
            (y, _) = conv1d(transit.linear, y, channels, time, dilation: 1, stride: 1)
            x = y
            channels = transit.linear.outChannels
        }
        x = normalizedReLU(outNorm, x, channels, time)
        return FeatureMap(rows: channels, frames: time, values: x)
    }

    /// Statistics pooling (mean, unbiased standard deviation) of `frames`, then the projection.
    func embedding(_ map: FeatureMap, frames range: Range<Int>) -> [Float] {
        let lo = max(0, range.lowerBound), hi = min(map.frames, range.upperBound)
        let n = max(hi - lo, 1)
        var stats = [Float](repeating: 0, count: 2 * map.rows)
        var centered = [Float](repeating: 0, count: n)
        map.values.withUnsafeBufferPointer { values in
            for r in 0..<map.rows {
                let row = values.baseAddress! + r * map.frames + lo
                var mean: Float = 0
                vDSP_meanv(row, 1, &mean, vDSP_Length(n))
                var negMean = -mean, sumSquares: Float = 0
                vDSP_vsadd(row, 1, &negMean, &centered, 1, vDSP_Length(n))
                vDSP_svesq(centered, 1, &sumSquares, vDSP_Length(n))
                stats[r] = mean
                stats[map.rows + r] = (sumSquares / Float(max(n - 1, 1)) + 1e-7).squareRoot()
            }
        }
        var out = [Float](repeating: 0, count: Self.dimension)
        vDSP_mmul(dense.weight, 1, stats, 1, &out, 1, vDSP_Length(Self.dimension), 1, vDSP_Length(stats.count))
        vDSP_vadd(out, 1, dense.bias, 1, &out, 1, vDSP_Length(Self.dimension))
        return out
    }

    func embed(_ samples: [Float]) -> [Float]? {
        guard let map = featureMap(samples) else { return nil }
        return embedding(map, frames: 0..<map.frames)
    }

    // MARK: Layers

    /// BN-ReLU on the input, 1×1 conv (+BN-ReLU), then the context-aware masked conv. Returns 32 × time.
    private func denseLayer(_ layer: DenseLayer, _ input: [Float], _ channels: Int, _ time: Int) -> [Float] {
        var x = normalizedReLU(layer.norm1, input, channels, time)
        (x, _) = conv1d(layer.linear1, x, channels, time, dilation: 1, stride: 1)
        relu(&x)
        let bn = layer.linear1.outChannels
        var (y, _) = conv1d(layer.local, x, bn, time, dilation: layer.dilation, stride: 1)

        // Context: the utterance mean plus the mean of the 100-frame segment each column falls in.
        let segment = 100, segments = (time + segment - 1) / segment
        var global = [Float](repeating: 0, count: bn)
        var context = [Float](repeating: 0, count: bn * segments)  // bn × segments
        x.withUnsafeBufferPointer { p in
            for c in 0..<bn {
                let row = p.baseAddress! + c * time
                vDSP_meanv(row, 1, &global[c], vDSP_Length(time))
                for s in 0..<segments {
                    let start = s * segment, count = min(segment, time - start)
                    var mean: Float = 0
                    vDSP_meanv(row + start, 1, &mean, vDSP_Length(count))
                    context[c * segments + s] = mean + global[c]
                }
            }
        }
        var (hidden, _) = conv1d(layer.context1, context, bn, segments, dilation: 1, stride: 1)
        relu(&hidden)
        var (mask, _) = conv1d(layer.context2, hidden, layer.context1.outChannels, segments, dilation: 1, stride: 1)
        // Sigmoid: 1 / (1 + e^-x).
        var count = Int32(mask.count)
        var minusOne: Float = -1, one: Float = 1
        vDSP_vsmul(mask, 1, &minusOne, &mask, 1, vDSP_Length(mask.count))
        vvexpf(&mask, mask, &count)
        vDSP_vsadd(mask, 1, &one, &mask, 1, vDSP_Length(mask.count))
        vvrecf(&mask, mask, &count)

        let out = layer.local.outChannels
        y.withUnsafeMutableBufferPointer { p in
            for c in 0..<out {
                for s in 0..<segments {
                    let start = s * segment, n = min(segment, time - start)
                    var m = mask[c * segments + s]
                    vDSP_vsmul(p.baseAddress! + c * time + start, 1, &m, p.baseAddress! + c * time + start, 1, vDSP_Length(n))
                }
            }
        }
        return y
    }

    private func normalizedReLU(_ norm: Norm, _ input: [Float], _ channels: Int, _ time: Int) -> [Float] {
        var out = [Float](repeating: 0, count: channels * time)
        input.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for c in 0..<channels {
                    var scale = norm.scale[c], shift = norm.shift[c]
                    vDSP_vsmsa(src.baseAddress! + c * time, 1, &scale, &shift, dst.baseAddress! + c * time, 1, vDSP_Length(time))
                }
            }
        }
        relu(&out)
        return out
    }

    private func relu(_ x: inout [Float]) {
        var zero: Float = 0
        vDSP_vthr(x, 1, &zero, &x, 1, vDSP_Length(x.count))
    }

    /// 1-D convolution over channels × time, padding (k−1)/2·dilation, as im2col + matrix multiply.
    private func conv1d(_ conv: Conv, _ input: [Float], _ channels: Int, _ time: Int,
                        dilation: Int, stride: Int) -> ([Float], Int) {
        let k = conv.kernel, pad = (k - 1) / 2 * dilation
        let outT = (time + 2 * pad - dilation * (k - 1) - 1) / stride + 1
        var output = [Float](repeating: 0, count: conv.outChannels * outT)
        if k == 1 && stride == 1 {
            vDSP_mmul(conv.weight, 1, input, 1, &output, 1,
                      vDSP_Length(conv.outChannels), vDSP_Length(outT), vDSP_Length(channels))
        } else {
            let depth = channels * k
            var columns = [Float](repeating: 0, count: depth * outT)
            input.withUnsafeBufferPointer { src in
                columns.withUnsafeMutableBufferPointer { cols in
                    for c in 0..<channels {
                        let row = src.baseAddress! + c * time
                        for j in 0..<k {
                            let line = cols.baseAddress! + (c * k + j) * outT
                            let offset = j * dilation - pad
                            for t in 0..<outT {
                                let i = t * stride + offset
                                line[t] = i >= 0 && i < time ? row[i] : 0
                            }
                        }
                    }
                }
            }
            vDSP_mmul(conv.weight, 1, columns, 1, &output, 1,
                      vDSP_Length(conv.outChannels), vDSP_Length(outT), vDSP_Length(depth))
        }
        output.withUnsafeMutableBufferPointer { out in
            for o in 0..<conv.outChannels {
                var bias = conv.bias[o]
                guard bias != 0 else { continue }
                vDSP_vsadd(out.baseAddress! + o * outT, 1, &bias, out.baseAddress! + o * outT, 1, vDSP_Length(outT))
            }
        }
        return (output, outT)
    }

    /// 2-D convolution over channels × height (frequency) × width (time), stride along height only,
    /// padding k/2. Returns the output and its height; the width is unchanged.
    private func conv2d(_ conv: Conv, _ input: [Float], _ height: Int, _ width: Int, stride s: Int) -> ([Float], Int) {
        let k = conv.kernel, pad = k / 2
        let outH = (height + 2 * pad - k) / s + 1
        let depth = conv.inChannels * k * k
        let rowsPerBand = max(1, min(outH, (1 << 21) / max(depth * width, 1)))
        var output = [Float](repeating: 0, count: conv.outChannels * outH * width)
        var columns = [Float](repeating: 0, count: depth * rowsPerBand * width)
        var product = [Float](repeating: 0, count: conv.outChannels * rowsPerBand * width)

        input.withUnsafeBufferPointer { src in
            for band in stride(from: 0, to: outH, by: rowsPerBand) {
                let rows = min(rowsPerBand, outH - band), span = rows * width
                columns.withUnsafeMutableBufferPointer { cols in
                    var r = 0
                    for c in 0..<conv.inChannels {
                        let plane = src.baseAddress! + c * height * width
                        for kh in 0..<k {
                            for kw in 0..<k {
                                let dst = cols.baseAddress! + r * span
                                for oh in 0..<rows {
                                    let line = dst + oh * width
                                    let ih = (band + oh) * s + kh - pad
                                    guard ih >= 0, ih < height else {
                                        line.update(repeating: 0, count: width)
                                        continue
                                    }
                                    let srcRow = plane + ih * width
                                    for ow in 0..<width {
                                        let iw = ow + kw - pad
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
                                       out.baseAddress! + o * outH * width + band * width, 1, vDSP_Length(span))
                        }
                    }
                }
            }
        }
        return (output, outH)
    }
}
