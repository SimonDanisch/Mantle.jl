# A device whose page is not there.
#
# A precompile workload has no page, and what a device does is still what has to be
# compiled: the host code that builds a scene and renders it, and the kernels, each of
# which is compiled when it is first launched. `Mantle.webgpudevice(session; page = false)`
# is a device for that. It sends what a device sends, to a session nobody reads, and
# where a device waits for its page's answer it gives the answer itself: what a page
# says whose GPU has run nothing. Everything is launched and nothing runs.
#
# A value that is read back from the GPU is zero. Code that reads one back to decide
# what to do next (a count that is zero skips what it counts) is not compiled past
# that point: such a value has to come from the host.

"""
    portable_adapter() -> Dict

What a page says about its device (`open`) that offers WebGPU's default limits and
none of its optional features: every page that has WebGPU has at least that.
"""
function portable_adapter()
    limits = Dict{String, Any}(
        "maxBufferSize" => 268435456, "maxStorageBufferBindingSize" => 134217728,
        "maxStorageBuffersPerShaderStage" => 8, "maxComputeWorkgroupStorageSize" => 16384,
        "maxComputeInvocationsPerWorkgroup" => 256, "maxComputeWorkgroupSizeX" => 256,
        "maxComputeWorkgroupSizeY" => 256, "maxComputeWorkgroupSizeZ" => 64,
        "maxComputeWorkgroupsPerDimension" => 65535, "maxDynamicStorageBuffersPerPipelineLayout" => 4,
        "minStorageBufferOffsetAlignment" => 256, "maxBindGroups" => 4)
    return Dict{Any, Any}(
        "id" => 1, "vendor" => "", "architecture" => "", "description" => "",
        "subgroupMinSize" => 0, "subgroupMaxSize" => 0, "subgroupSize" => 0,
        "features" => Any[], "limits" => limits, "pipelineKeys" => Any[], "countedGates" => true)
end

"Whether `d` has a page that runs what it sends; without one it answers itself ([`unasked`](@ref))."
haspage(d::WebGPUDevice) = get(d.info, :page, true)::Bool

"""
    unasked(d, Val(name), args...)

What the page of `d` would answer to `name(args...)` if its GPU had run nothing: the
answer of a device whose page is not there.
"""
unasked(::WebGPUDevice, ::Val{:finish}, id) = 0
unasked(::WebGPUDevice, ::Val{:canvasScale}, id) = 1
unasked(::WebGPUDevice, ::Val{:createCanvas}, args...) = true
# a page paces a window at the rate of its display
unasked(::WebGPUDevice, ::Val{:canvasFrame}, args...) = (sleep(1 / 60); true)
unasked(::WebGPUDevice, ::Val{:profileReplay}, args...) = Any[]
unasked(::WebGPUDevice, ::Val{:createPipeline}, args...) =
    Dict{String, Any}("ok" => true, "cached" => false, "messages" => Any[])
unasked(::WebGPUDevice, ::Val{:createRenderPipeline}, args...) = Dict{String, Any}("ok" => true, "messages" => Any[])
unasked(d::WebGPUDevice, ::Val{:createComputePipelines}, id, requests) =
    Any[unasked(d, Val(:createPipeline)) for _ in requests]
"`n` bytes that were read back from a GPU that has run nothing, as a page sends bytes."
unread(n::Integer) = Bonito.MsgPack.Extension(18, zeros(UInt8, n))

unasked(::WebGPUDevice, ::Val{:readMapped}, id, mirror, offset, nbytes) = unread(nbytes)
function unasked(::WebGPUDevice, ::Val{:readBuffer}, id, buffer, first, nbytes, commands, argbuffer, args, synchronize)
    return synchronize ? Dict{String, Any}("word" => 0, "bytes" => unread(nbytes)) : unread(nbytes)
end
