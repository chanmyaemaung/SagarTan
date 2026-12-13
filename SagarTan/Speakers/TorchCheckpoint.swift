import Foundation

/// float32 tensors from a PyTorch `.bin`/`.pt` checkpoint (a zip of `data.pkl` plus one raw file per storage),
/// for models published only in that format.
///
/// `data.pkl` is read by a small pickle interpreter that only builds plain values: it never imports or runs
/// anything. `_rebuild_tensor_v2` calls become tensor references and every other call becomes an opaque
/// object, so a checkpoint can't execute code here the way `torch.load` can.
nonisolated struct TorchCheckpoint {
    enum LoadError: LocalizedError {
        case badArchive(String)
        case badPickle(String)
        case missing(String)

        var errorDescription: String? {
            switch self {
            case .badArchive(let why): "The model file isn't a valid PyTorch archive (\(why))."
            case .badPickle(let why): "The model file's index couldn't be read (\(why))."
            case .missing(let name): "The model file has no tensor named \(name)."
            }
        }
    }

    struct Tensor {
        let shape: [Int]
        let values: [Float]
    }

    private let tensors: [String: Tensor]

    var names: [String] { Array(tensors.keys) }

    init(url: URL) throws {
        let file = try MappedFile(url: url)
        let entries = try ZipDirectory(file)
        guard let pickleName = entries.names.first(where: { $0.hasSuffix("/data.pkl") || $0 == "data.pkl" }) else {
            throw LoadError.badArchive("no data.pkl")
        }
        let prefix = String(pickleName.dropLast("data.pkl".count))
        var unpickler = Unpickler(try entries.data(pickleName))
        let root = try unpickler.load()

        // pyannote wraps the weights as {"state_dict": …}; a bare state dict works too.
        var stateDict = root.dictionary ?? []
        if let inner = stateDict.first(where: { $0.0.string == "state_dict" })?.1.dictionary { stateDict = inner }

        var tensors: [String: Tensor] = [:]
        for (key, value) in stateDict {
            guard let name = key.string, case .tensor(let ref) = value, ref.storageType == "FloatStorage" else { continue }
            let count = ref.shape.reduce(1, *)
            // Only plain contiguous tensors: everything these models need.
            var expected = 1
            for (size, stride) in zip(ref.shape, ref.stride).reversed() {
                guard size == 1 || stride == expected else { throw LoadError.badPickle("\(name) isn't contiguous") }
                expected *= size
            }
            let bytes = try entries.data(prefix + "data/" + ref.storageKey)
            let start = ref.offset * 4
            guard start + count * 4 <= bytes.count else { throw LoadError.badArchive("\(name) is truncated") }
            var values = [Float](repeating: 0, count: count)
            values.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: UnsafeRawBufferPointer(rebasing: bytes[start..<start + count * 4]))
            }
            tensors[name] = Tensor(shape: ref.shape, values: values)
        }
        guard !tensors.isEmpty else { throw LoadError.badPickle("no float tensors") }
        self.tensors = tensors
    }

    func tensor(_ name: String) throws -> Tensor {
        guard let tensor = tensors[name] else { throw LoadError.missing(name) }
        return tensor
    }
}

// MARK: Zip

/// The entries of a zip archive stored without compression, as `torch.save` writes them.
nonisolated private struct ZipDirectory {
    private let file: MappedFile
    private var ranges: [String: Range<Int>] = [:]

    var names: [String] { Array(ranges.keys) }

    init(_ file: MappedFile) throws {
        self.file = file
        func u16(_ at: Int) -> Int { Int(file.base.loadUnaligned(fromByteOffset: at, as: UInt16.self).littleEndian) }
        func u32(_ at: Int) -> Int { Int(file.base.loadUnaligned(fromByteOffset: at, as: UInt32.self).littleEndian) }
        func u64(_ at: Int) -> Int { Int(file.base.loadUnaligned(fromByteOffset: at, as: UInt64.self).littleEndian) }

        // End of central directory: the last 22+ bytes, before an optional comment.
        guard file.count >= 22 else { throw TorchCheckpoint.LoadError.badArchive("too small") }
        var eocd = file.count - 22
        while eocd >= max(0, file.count - 22 - 65_535), u32(eocd) != 0x0605_4B50 { eocd -= 1 }
        guard eocd >= 0, u32(eocd) == 0x0605_4B50 else { throw TorchCheckpoint.LoadError.badArchive("no directory") }
        var count = u16(eocd + 10)
        var offset = u32(eocd + 16)
        // Zip64: the real values are in the zip64 end record, found through its locator.
        if (count == 0xFFFF || offset == 0xFFFF_FFFF), eocd >= 20, u32(eocd - 20) == 0x0706_4B50 {
            let record = u64(eocd - 20 + 8)
            guard record + 56 <= file.count, u32(record) == 0x0606_4B50 else {
                throw TorchCheckpoint.LoadError.badArchive("bad zip64 record")
            }
            count = u64(record + 32)
            offset = u64(record + 48)
        }

        for _ in 0..<count {
            guard offset + 46 <= file.count, u32(offset) == 0x0201_4B50 else {
                throw TorchCheckpoint.LoadError.badArchive("bad directory entry")
            }
            let method = u16(offset + 10)
            var size = u32(offset + 24)
            let nameLength = u16(offset + 28), extraLength = u16(offset + 30), commentLength = u16(offset + 32)
            var local = u32(offset + 42)
            let name = String(decoding: UnsafeRawBufferPointer(start: file.base + offset + 46, count: nameLength),
                              as: UTF8.self)
            // Zip64 extra field: sizes and offset that didn't fit in 32 bits, in this order.
            var extra = offset + 46 + nameLength
            let extraEnd = extra + extraLength
            while extra + 4 <= extraEnd {
                let id = u16(extra), length = u16(extra + 2)
                if id == 0x0001 {
                    var field = extra + 4
                    if u32(offset + 24) == 0xFFFF_FFFF { size = u64(field); field += 8 }
                    if u32(offset + 20) == 0xFFFF_FFFF { field += 8 }
                    if u32(offset + 42) == 0xFFFF_FFFF { local = u64(field) }
                }
                extra += 4 + length
            }
            guard method == 0 else { throw TorchCheckpoint.LoadError.badArchive("\(name) is compressed") }
            guard local + 30 <= file.count, u32(local) == 0x0403_4B50 else {
                throw TorchCheckpoint.LoadError.badArchive("bad entry header")
            }
            let start = local + 30 + u16(local + 26) + u16(local + 28)
            guard start + size <= file.count else { throw TorchCheckpoint.LoadError.badArchive("\(name) is truncated") }
            ranges[name] = start..<start + size
            offset += 46 + nameLength + extraLength + commentLength
        }
    }

    func data(_ name: String) throws -> UnsafeRawBufferPointer {
        guard let range = ranges[name] else { throw TorchCheckpoint.LoadError.badArchive("no \(name)") }
        return file.bytes(range)
    }
}

// MARK: Pickle

nonisolated private struct TensorRef {
    let storageType: String
    let storageKey: String
    let offset: Int
    let shape: [Int]
    let stride: [Int]
}

nonisolated private indirect enum PickleValue {
    case none
    case bool(Bool)
    case int(Int)
    case float(Double)
    case string(String)
    case bytes
    case tuple([PickleValue])
    case list([PickleValue])
    case dict([(PickleValue, PickleValue)])
    case global(String)
    /// The result of calling something other than `_rebuild_tensor_v2` or `OrderedDict`.
    case object(String)
    case tensor(TensorRef)
    case persistent([PickleValue])
    case mark

    var string: String? { if case .string(let s) = self { s } else { nil } }
    var int: Int? { if case .int(let i) = self { i } else { nil } }
    var dictionary: [(PickleValue, PickleValue)]? { if case .dict(let d) = self { d } else { nil } }
    var items: [PickleValue]? {
        switch self {
        case .tuple(let items), .list(let items), .persistent(let items): items
        default: nil
        }
    }
}

/// A pickle (protocol ≤ 5) interpreter that builds values and records calls without making them.
nonisolated private struct Unpickler {
    private let data: UnsafeRawBufferPointer
    private var at = 0
    private var stack: [PickleValue] = []
    private var memo: [Int: PickleValue] = [:]

    init(_ data: UnsafeRawBufferPointer) { self.data = data }

    private typealias Failure = TorchCheckpoint.LoadError

    private mutating func byte() throws -> UInt8 {
        guard at < data.count else { throw Failure.badPickle("unexpected end") }
        defer { at += 1 }
        return data[at]
    }

    private mutating func bytes(_ n: Int) throws -> UnsafeRawBufferPointer {
        guard n >= 0, at + n <= data.count else { throw Failure.badPickle("unexpected end") }
        defer { at += n }
        return UnsafeRawBufferPointer(rebasing: data[at..<at + n])
    }

    private mutating func uint(_ n: Int) throws -> Int {
        let raw = try bytes(n)
        var value = 0
        for b in raw.reversed() { value = value << 8 | Int(b) }
        return value
    }

    private mutating func line() throws -> String {
        guard let end = data[at...].firstIndex(of: 0x0A) else { throw Failure.badPickle("unterminated line") }
        defer { at = end + 1 }
        return String(decoding: UnsafeRawBufferPointer(rebasing: data[at..<end]), as: UTF8.self)
    }

    private mutating func pop() throws -> PickleValue {
        guard let value = stack.popLast() else { throw Failure.badPickle("stack underflow") }
        return value
    }

    /// Pops back to the last MARK and returns what was above it.
    private mutating func popToMark() throws -> [PickleValue] {
        guard let mark = stack.lastIndex(where: { if case .mark = $0 { true } else { false } }) else {
            throw Failure.badPickle("missing mark")
        }
        let items = Array(stack[(mark + 1)...])
        stack.removeSubrange(mark...)
        return items
    }

    private mutating func addItems(_ pairs: [PickleValue]) throws {
        guard pairs.count % 2 == 0 else { throw Failure.badPickle("odd dict items") }
        let target = try pop()
        guard case .dict(var dict) = target else { return stack.append(target) } // setting state on an object
        for i in stride(from: 0, to: pairs.count, by: 2) { dict.append((pairs[i], pairs[i + 1])) }
        stack.append(.dict(dict))
    }

    private func call(_ callable: PickleValue, _ args: [PickleValue]) -> PickleValue {
        guard case .global(let name) = callable else { return .object("?") }
        switch name {
        case "collections.OrderedDict":
            return .dict([])
        case "torch._utils._rebuild_tensor_v2":
            guard args.count >= 4, let storage = args[0].items, storage.count >= 3,
                  case .global(let type) = storage[1], let key = storage[2].string,
                  let offset = args[1].int,
                  let shape = args[2].items?.compactMap(\.int), let stride = args[3].items?.compactMap(\.int)
            else { return .object(name) }
            return .tensor(TensorRef(storageType: String(type.split(separator: ".").last ?? ""),
                                     storageKey: key, offset: offset, shape: shape, stride: stride))
        default:
            return .object(name)
        }
    }

    mutating func load() throws -> PickleValue {
        while true {
            let op = try byte()
            switch op {
            case 0x80: _ = try byte()                                   // PROTO
            case 0x95: _ = try bytes(8)                                 // FRAME
            case 0x2E: return try pop()                                 // STOP
            case 0x28: stack.append(.mark)                              // MARK
            case 0x4E: stack.append(.none)                              // NONE
            case 0x88: stack.append(.bool(true))                        // NEWTRUE
            case 0x89: stack.append(.bool(false))                       // NEWFALSE
            case 0x4B: stack.append(.int(try uint(1)))                  // BININT1
            case 0x4D: stack.append(.int(try uint(2)))                  // BININT2
            case 0x4A: stack.append(.int(Int(Int32(truncatingIfNeeded: try uint(4)))))  // BININT
            case 0x8A:                                                  // LONG1
                let n = try uint(1)
                let raw = try bytes(n)
                guard n <= 8 else { stack.append(.int(0)); continue }
                var value = 0
                for b in raw.reversed() { value = value << 8 | Int(b) }
                if n > 0, n < 8, raw[n - 1] & 0x80 != 0 { value -= 1 << (8 * n) }
                stack.append(.int(value))
            case 0x47:                                                  // BINFLOAT (big-endian)
                let raw = try bytes(8)
                var bits: UInt64 = 0
                for b in raw { bits = bits << 8 | UInt64(b) }
                stack.append(.float(Double(bitPattern: bits)))
            case 0x58: stack.append(.string(String(decoding: try bytes(try uint(4)), as: UTF8.self)))  // BINUNICODE
            case 0x8C: stack.append(.string(String(decoding: try bytes(try uint(1)), as: UTF8.self)))  // SHORT_BINUNICODE
            case 0x8D: stack.append(.string(String(decoding: try bytes(try uint(8)), as: UTF8.self)))  // BINUNICODE8
            case 0x55: stack.append(.string(String(decoding: try bytes(try uint(1)), as: UTF8.self)))  // SHORT_BINSTRING
            case 0x54: stack.append(.string(String(decoding: try bytes(try uint(4)), as: UTF8.self)))  // BINSTRING
            case 0x43: _ = try bytes(try uint(1)); stack.append(.bytes)  // SHORT_BINBYTES
            case 0x42: _ = try bytes(try uint(4)); stack.append(.bytes)  // BINBYTES
            case 0x29: stack.append(.tuple([]))                         // EMPTY_TUPLE
            case 0x85: stack.append(.tuple([try pop()]))                // TUPLE1
            case 0x86:                                                  // TUPLE2
                let b = try pop(), a = try pop()
                stack.append(.tuple([a, b]))
            case 0x87:                                                  // TUPLE3
                let c = try pop(), b = try pop(), a = try pop()
                stack.append(.tuple([a, b, c]))
            case 0x74: stack.append(.tuple(try popToMark()))            // TUPLE
            case 0x5D: stack.append(.list([]))                          // EMPTY_LIST
            case 0x6C: stack.append(.list(try popToMark()))             // LIST
            case 0x61:                                                  // APPEND
                let item = try pop()
                if case .list(var list) = try pop() { list.append(item); stack.append(.list(list)) }
                else { throw Failure.badPickle("append to non-list") }
            case 0x65:                                                  // APPENDS
                let items = try popToMark()
                let target = try pop()
                if case .list(let list) = target { stack.append(.list(list + items)) } else { stack.append(target) }
            case 0x7D: stack.append(.dict([]))                          // EMPTY_DICT
            case 0x64:                                                  // DICT
                let items = try popToMark()
                stack.append(.dict([]))
                try addItems(items)
            case 0x73:                                                  // SETITEM
                let value = try pop(), key = try pop()
                try addItems([key, value])
            case 0x75: try addItems(try popToMark())                    // SETITEMS
            case 0x63:                                                  // GLOBAL
                let module = try line(), name = try line()
                stack.append(.global("\(module).\(name)"))
            case 0x93:                                                  // STACK_GLOBAL
                let name = try pop(), module = try pop()
                stack.append(.global("\(module.string ?? "").\(name.string ?? "")"))
            case 0x52:                                                  // REDUCE
                let args = try pop(), callable = try pop()
                stack.append(call(callable, args.items ?? []))
            case 0x81:                                                  // NEWOBJ
                let args = try pop(), cls = try pop()
                stack.append(call(cls, args.items ?? []))
            case 0x62: _ = try pop()                                    // BUILD: drop the state
            case 0x51: stack.append(.persistent(try pop().items ?? [])) // BINPERSID
            case 0x71: memo[try uint(1)] = stack.last                   // BINPUT
            case 0x72: memo[try uint(4)] = stack.last                   // LONG_BINPUT
            case 0x94: memo[memo.count] = stack.last                    // MEMOIZE
            case 0x68, 0x6A:                                            // BINGET, LONG_BINGET
                let index = try uint(op == 0x68 ? 1 : 4)
                guard let value = memo[index] else { throw Failure.badPickle("bad memo reference") }
                stack.append(value)
            case 0x30: _ = try pop()                                    // POP
            case 0x32: if let last = stack.last { stack.append(last) }  // DUP
            default:
                throw Failure.badPickle(String(format: "unsupported opcode 0x%02X", op))
            }
        }
    }
}
