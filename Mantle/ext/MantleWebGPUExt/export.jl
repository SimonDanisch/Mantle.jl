# ── export: a recorded plan as a program a page runs without Julia ─────────────
#
# A bake is what one adapter needs: the heaps, sized to the bytes in use, and their
# contents; the argument and readback buffers; the compute pipelines printed for that
# many heaps; the plan's recordings; and the executor calls of one run. `graph.js`
# loads the first bake the page's adapter supports and repeats the calls of a run
# after writing its inputs.

"""Where an export writes: bytes go to files of `dir/data`, named by their hash."""
struct ExportFiles
    dir::String
end

"""
The file of `dir/data` that holds `bytes`, written if it is new. Files are gzipped and named
by the SHA-256 of what they hold; `graph.js` inflates them.
"""
datafile(files::ExportFiles, bytes::AbstractVector{UInt8}) =
    gzipfile(files, "data/" * bytes2hex(Bonito.SHA.sha256(bytes)) * ".bin.gz", bytes)

function gzipfile(files::ExportFiles, name::String, bytes)
    path = joinpath(files.dir, name)
    isfile(path) || write(path, Bonito.CodecZlib.transcode(Bonito.CodecZlib.GzipCompressor, bytes))
    return name
end

exportdevice(d::WebGPUDevice) = d
exportdevice(d) = throw(ArgumentError("export!: the plan belongs to $(Mantle.devicename(d)), not to a WebGPU device"))

function Mantle.export!(dir::AbstractString, pl::Mantle.Plan; inputs::NamedTuple = (;),
                        outputs::NamedTuple = (;), sources::AbstractDict = Dict{String, Any}(),
                        chunk::Integer = 16 << 20)
    d = exportdevice(pl.graph.dev)
    Mantle.record!(pl)
    pl.recording === nothing && throw(ArgumentError(
        "export!: the plan has no recording: the host walks its passes, which a page cannot do without Julia"))
    Mantle.waitidle(d)
    files = ExportFiles(String(dir))
    foreach(sub -> mkpath(joinpath(dir, sub)), ("data", "shaders", "bakes"))
    heaps = heapsinuse(d)
    data = snapshot(files, d, heaps, Int(chunk), sources)
    # After the snapshot: a run changes the memory the page starts from.
    calls = capturerun(d, pl)
    recordings = Dict(id => lock(() -> d.page.recordings[id], d.lock) for id in recordedids(calls))
    commands = [Iterators.flatten(values(recordings))..., Iterators.flatten(runcommands(c) for c in calls)...]
    foreach(exportable, commands)
    pipelines = sort!(unique(c["pipeline"] for c in commands if c["op"] == "dispatch"))
    shaders = [exportshader(files, d, id, length(heaps)) for id in pipelines]
    bake = Dict{String, Any}(
        "adapter" => Dict(k => get(d.info, k, "") for k in ("vendor", "architecture", "description")),
        "requirements" => requirements(d, shaders, heaps, commands),
        "heaps" => Dict("ids" => first.(heaps), "sizes" => last.(heaps)),
        "argbuffer" => d.args,
        "buffers" => exportbuffers(d, bufferids(commands, calls, d)),
        "pipelines" => shaders,
        "recordings" => Dict(string(id) => cmds for (id, cmds) in recordings),
        "data" => data,
        "inputs" => [exportslot(d, k, v) for (k, v) in pairs(inputs)],
        "outputs" => [exportslot(d, k, v) for (k, v) in pairs(outputs)],
        "calls" => calls)
    name = bakename(d)
    open(io -> json(io, files, bake), joinpath(dir, "bakes", name * ".json"), "w")
    open(io -> json(io, files, bake["requirements"]), joinpath(dir, "bakes", name * ".requirements.json"), "w")
    writeindex(dir)
    for script in ("executor.js", "graph.js")
        cp(joinpath(@__DIR__, script), joinpath(dir, script); force = true)
    end
    return dir
end

"""`(buffer id, bytes in use)` of heap 0 and of every heap up to the last one in use."""
function heapsinuse(d::WebGPUDevice)
    peaks = lock(() -> [h.peak for h in d.allocators], d.lock)
    last = something(findlast(>(HEAP_ALIGN), peaks), 1)
    return [(d.heaps[k], peaks[k]) for k in 1:last]
end

"""
The heaps' bytes in use. An upload piece whose SHA-256 is a key of `sources` is a
reference to the value, where the page fetches it; the other bytes go to files of at
most `chunk` bytes. Zeros are left out where 64 KiB or more of them lie together: a new
buffer is zero.
"""
function snapshot(files::ExportFiles, d::WebGPUDevice, heaps, chunk::Int, sources::AbstractDict)
    parts = Dict{String, Any}[]
    found = [UnitRange{Int}[] for _ in heaps]
    uploads = isempty(sources) ? Pair{Tuple{Int, Int}, Int}[] : sort!(collect(lock(() -> copy(d.page.uploads), d.lock)))
    for ((k, byte), n) in uploads
        k < length(heaps) && byte + n <= last(heaps[k + 1]) && byte % 4 == 0 && n % 4 == 0 || continue
        isempty(found[k + 1]) || byte > last(last(found[k + 1])) || continue
        digest = bytes2hex(Bonito.SHA.sha256(readheap(d, k, byte, n)))
        source = get(sources, digest, nothing)
        source === nothing && continue
        push!(found[k + 1], byte:(byte + n - 1))
        push!(parts, Dict{String, Any}("heap" => k, "offset" => byte, "size" => n, "sha256" => digest, "source" => source))
    end
    for (k, (_, bytes)) in enumerate(heaps), offset in 0:chunk:(bytes - 1)
        for r in uncovered(offset:(min(offset + chunk, bytes) - 1), found[k])
            data = readheap(d, k - 1, first(r), length(r))
            for span in nonzerospans(data)
                push!(parts, Dict{String, Any}("heap" => k - 1, "offset" => first(r) + first(span) - 1,
                                               "file" => datafile(files, data[span])))
            end
        end
    end
    return parts
end

"""
The spans of `data` that hold its non-zero bytes, split where `gap` or more zero bytes lie
between them, in whole 4-byte words: the unit of a heap write. `data` starts on a word.
"""
function nonzerospans(data::AbstractVector{UInt8}; gap::Int = 64 << 10)
    spans = UnitRange{Int}[]
    from = findfirst(!iszero, data)
    while from !== nothing
        to = from
        next = findnext(!iszero, data, to + 1)
        while next !== nothing && next - to <= gap
            to = next
            next = findnext(!iszero, data, to + 1)
        end
        push!(spans, (4 * ((from - 1) ÷ 4) + 1):min(length(data), 4 * cld(to, 4)))
        from = next
    end
    return spans
end

"""The pieces of `r` outside the sorted, disjoint ranges `covered`."""
function uncovered(r::UnitRange{Int}, covered::Vector{UnitRange{Int}})
    pieces = UnitRange{Int}[]
    at = first(r)
    for c in covered
        last(c) < at && continue
        first(c) > last(r) && break
        first(c) > at && push!(pieces, at:(first(c) - 1))
        at = last(c) + 1
    end
    at <= last(r) && push!(pieces, at:last(r))
    return pieces
end

"""The executor calls one `run!` of `pl` makes: what the page repeats for each run of the graph."""
function capturerun(d::WebGPUDevice, pl::Mantle.Plan)
    Mantle.flush!(d)
    calls = Tuple{String, Tuple}[]
    lock(() -> (d.page.capture = calls), d.lock)
    try
        Mantle.run!(pl)
        Mantle.flush!(d)
    finally
        lock(() -> (d.page.capture = nothing), d.lock)
    end
    Mantle.waitidle(d)
    return [Dict{String, Any}("name" => name, "args" => collect(Any, args)) for (name, args) in calls if repeated(name)]
end

"""Whether the page repeats executor call `name` of a run. The others change what the export writes out anyway."""
function repeated(name::String)
    name in ("replay", "submit", "writeBuffer") && return true
    name in ("record", "forget", "createBuffer", "createReadback", "destroyBuffer", "finish") && return false
    throw(ArgumentError("export!: a run called the executor's `$name`, which a page cannot repeat"))
end

"""The commands of a captured call: a replay's or a submission's open batch."""
runcommands(c::Dict{String, Any}) = runcommands(Val(Symbol(c["name"])), c["args"])
runcommands(::Val{:replay}, (recids, commands)) = commands
runcommands(::Val{:submit}, (commands,)) = commands
runcommands(::Val, args) = ()

recordedids(calls) = Set(id for c in calls if c["name"] == "replay" for id in c["args"][1])

exportable(c::Dict{String, Any}) = c["op"] in ("dispatch", "copy", "write") ? nothing :
    throw(ArgumentError("export!: the plan uses `$(c["op"])` commands, and an exported plan runs compute work only"))

"""The ids of the buffers other than heaps that the commands and calls use."""
function bufferids(commands, calls, d::WebGPUDevice)
    ids = Set{Int}([d.args])
    for c in commands
        for key in ("args", "src", "dst")
            haskey(c, key) && push!(ids, c[key])
        end
    end
    for c in calls
        c["name"] == "writeBuffer" && push!(ids, c["args"][1])
    end
    return setdiff(ids, d.heaps)
end

function exportbuffers(d::WebGPUDevice, ids)
    return map(sort!(collect(ids))) do id
        size = lock(() -> get(d.page.readbacks, id, nothing), d.lock)
        size === nothing || return Dict{String, Any}("id" => id, "kind" => "readback", "size" => size)
        bytes = lock(() -> d.page.buffers[id], d.lock)
        entry = Dict{String, Any}("id" => id, "kind" => "storage", "size" => length(bytes))
        # The batch argument buffer is written by every submission that uses it.
        id == d.args || all(iszero, bytes) || (entry["data"] = bytes)
        return entry
    end
end

"""Pipeline `id`'s WGSL, printed for `heaps` heaps, as a file of `dir/shaders`."""
function exportshader(files::ExportFiles, d::WebGPUDevice, id::Int, heaps::Int)
    spec = lock(() -> d.page.shaders[id], d.lock)
    _, shader = generate_shader(spec.kernel, spec.arguments, spec.items, heaps, spec.linear, spec.width)
    name = gzipfile(files, "shaders/$(shader.digest).wgsl.gz", codeunits(shader.source))
    return Dict{String, Any}("id" => id, "digest" => shader.digest, "shader" => name,
                             "features" => wgslfeatures(shader.source))
end

"""The WebGPU features the `enable` directives of `source` need."""
wgslfeatures(source::AbstractString) =
    [feature for (directive, feature) in (("f16", "shader-f16"), ("subgroups", "subgroups"),
                                          ("chromium_experimental_subgroup_matrix", "chromium-experimental-subgroup-matrix"))
     if occursin(Regex("(?m)^\\s*enable\\s+$directive\\s*;"), source)]

"""
What an adapter needs for the bake: the features of its shaders, heaps as large as
these, a binding for each, the work-group sizes and counts the commands use, the
work-group memory of the device it was made on (its kernels size their tiles by it)
and, with subgroups, the same subgroup width.
"""
function requirements(d::WebGPUDevice, shaders, heaps, commands)
    largest = maximum(last, heaps)
    items = lock(() -> [d.page.shaders[s["id"]].items for s in shaders], d.lock)
    groups = [c["groups"] for c in commands if c["op"] == "dispatch"]
    limits = Dict{String, Any}("maxBufferSize" => largest, "maxStorageBufferBindingSize" => largest,
                               "maxStorageBuffersPerShaderStage" => length(heaps) + 1,
                               "maxComputeWorkgroupStorageSize" => limit(d, "maxComputeWorkgroupStorageSize"),
                               "maxComputeInvocationsPerWorkgroup" => maximum(prod, items; init = 1),
                               "maxComputeWorkgroupsPerDimension" => maximum(g -> maximum(g), groups; init = 1))
    for (k, axis) in enumerate("XYZ")
        limits["maxComputeWorkgroupSize$axis"] = maximum(i -> i[k], items; init = 1)
    end
    features = sort!(unique(String[f for s in shaders for f in s["features"]]))
    required = Dict{String, Any}("features" => features, "limits" => limits)
    "subgroups" in features && (required["subgroup"] = Mantle.caps(d).subgroup)
    return required
end

"""Where array `a` is in the heaps, for a page to write or read it as `name`."""
function exportslot(d::WebGPUDevice, name, a::WebGPUArray{T}) where {T}
    device(a) === d || throw(ArgumentError("export!: $name is on another device"))
    offset, bytes = heapoffset(a), length(a) * sizeof(T)
    offset % 4 == 0 && bytes % 4 == 0 || throw(ArgumentError(
        "export!: $name is $bytes bytes at byte $offset, and a page writes whole 4-byte words"))
    return Dict{String, Any}("name" => String(name), "buffer" => heapbuffer(d, heapindex(a)), "offset" => offset,
                             "size" => bytes, "type" => string(T), "dims" => collect(size(a)))
end
exportslot(d::WebGPUDevice, name, r::Mantle.Resource) = exportslot(d, name, Mantle.storage(r))
exportslot(d::WebGPUDevice, name, a::Mantle.DeviceArray) = exportslot(d, name, Mantle.deviceview(d, a))

"""A file name for the bake of `d`'s adapter; an export from the same adapter replaces it."""
function bakename(d::WebGPUDevice)
    words = filter(!isempty, [get(d.info, "vendor", ""), get(d.info, "architecture", "")])
    name = lowercase(replace(join(words, "-"), r"[^A-Za-z0-9]+" => "-"))
    return isempty(name) ? "adapter" : name
end

"""`dir/graph.json`: the bakes of `dir/bakes` with their requirements, the order a page tries them in."""
function writeindex(dir::AbstractString)
    bakes = sort!(filter(f -> endswith(f, ".json") && !endswith(f, ".requirements.json"), readdir(joinpath(dir, "bakes"))))
    open(joinpath(dir, "graph.json"), "w") do io
        print(io, "{\"format\":\"mantle-webgpu-graph\",\"version\":1,\"bakes\":[")
        for (i, bake) in enumerate(bakes)
            i > 1 && print(io, ',')
            print(io, "{\"file\":")
            jsonstring(io, "bakes/" * bake)
            print(io, ",\"requirements\":")
            write(io, read(joinpath(dir, "bakes", replace(bake, r"\.json$" => ".requirements.json"))))
            print(io, '}')
        end
        print(io, "]}")
    end
    return nothing
end

# A JSON writer for the bake: bytes become `{"$file": name}`, the file holding them.
json(io::IO, ::ExportFiles, x::AbstractString) = jsonstring(io, x)
json(io::IO, ::ExportFiles, x::Symbol) = jsonstring(io, String(x))
json(io::IO, ::ExportFiles, x::Bool) = print(io, x)
json(io::IO, ::ExportFiles, x::Integer) = print(io, Int(x))
json(io::IO, ::ExportFiles, x::AbstractFloat) =
    isfinite(x) ? print(io, Float64(x)) : throw(ArgumentError("export!: $x has no JSON form"))
json(io::IO, ::ExportFiles, ::Nothing) = print(io, "null")
function json(io::IO, files::ExportFiles, x::AbstractVector{UInt8})
    print(io, "{\"\$file\":")
    jsonstring(io, datafile(files, x))
    print(io, '}')
end
function json(io::IO, files::ExportFiles, x::Union{AbstractVector, Tuple})
    print(io, '[')
    for (i, y) in enumerate(x)
        i > 1 && print(io, ',')
        json(io, files, y)
    end
    print(io, ']')
end
function json(io::IO, files::ExportFiles, x::Union{AbstractDict, NamedTuple})
    print(io, '{')
    for (i, (k, v)) in enumerate(pairs(x))
        i > 1 && print(io, ',')
        jsonstring(io, string(k))
        print(io, ':')
        json(io, files, v)
    end
    print(io, '}')
end

function jsonstring(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"' || c == '\\'
            print(io, '\\', c)
        elseif c < ' '
            print(io, "\\u", string(UInt16(c); base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
end
