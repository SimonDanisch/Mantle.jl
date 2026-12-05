using Bonito, Mantle, KernelAbstractions, Test
using Bonito: @js_str

@kernel function graph_drain!(out, live, value)
    i = @index(Global)
    @inbounds out[i] += value[1]
    if i == 1
        @inbounds live[1] -= Int32(1)
    end
end

function test_webgpu_graph_calls()
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    calls = String[]
    device = Mantle.webgpudevice(; memory=32<<20, portable_compute=true,
        record_call=(name, _) -> push!(calls, name))
    try
        out = Mantle.Buffer(device, zeros(Int32, 128))
        live = Mantle.Buffer(device, Int32[2])
        value = Mantle.Buffer(device, Int32[3])
        graph = Mantle.Graph(device)
        Mantle.repeat!(graph, 32; while_nonzero=live) do _
            Mantle.dispatch!(graph, graph_drain!, (out, live, value), 128)
        end
        plan = Mantle.Plan(graph)
        try
            start = count(==("writeBuffer"), calls)
            desc = ext.graph_description(plan, (live, value))
            @test count(==("writeBuffer"), calls) - start == 1
            @test length(only(desc.batches)) > 1
            @test all(slot -> slot.shape == (1,) && slot.elementbytes == 4, desc.inputs)

            start = count(==("runGraph"), calls)
            Mantle.run!(plan)
            @test count(==("runGraph"), calls) - start == 1
            @test all(==(6), Array(Mantle.storage(out)))
            pipelines = count(name -> name in ("createPipeline", "createComputePipelines"), calls)

            executor = ext.executor_import(ext.device_executor(device))
            result = Bonito.evaljs_value(device.session, js"""
                $(executor).then(async M => {
                    const id = $(device.id);
                    const graph = M.prepareGraph(id, $(desc));
                    await M.callGraph(graph, [new Int32Array([3]), new Int32Array([99])], {
                        batchesPerFence: 2, shouldContinue: () => false,
                    });
                    await M.callGraph(graph, [new Int32Array([3]), new Int32Array([7])], {
                        batchesPerFence: 2, maxCommands: 8,
                    });

                    // A module exporting a function that forwards its two
                    // arguments to the imported call_graph(i32, i64).
                    const module = new Uint8Array([
                        0,97,115,109,1,0,0,0,
                        1,6,1,96,2,127,126,0,
                        2,21,1,6,109,97,110,116,108,101,10,99,97,108,108,95,103,114,97,112,104,0,0,
                        3,2,1,0,
                        7,7,1,3,114,117,110,0,1,
                        10,10,1,8,0,32,0,32,1,16,0,11
                    ]);
                    const memory = new WebAssembly.Memory({initial:1});
                    const view = new DataView(memory.buffer);
                    view.setBigUint64(0, 32n, true);
                    view.setBigUint64(8, 4n, true);
                    view.setBigUint64(16, 36n, true);
                    view.setBigUint64(24, 4n, true);
                    view.setInt32(32, 5, true);
                    view.setInt32(36, 4, true);
                    const mantle = M.graphImports(memory, new Map([[0, graph]]));
                    const { instance } = await WebAssembly.instantiate(module, { mantle });
                    instance.exports.run(0, 0n);
                    return { word: await M.finish(id) };
                }).catch(e => ({ error: String(e.stack || e) }))
            """; timeout=60)
            haskey(result, "error") && error(result["error"])
            @test result["word"] == 0
            @test count(name -> name in ("createPipeline", "createComputePipelines"), calls) == pipelines
            @test all(==(47), Array(Mantle.storage(out)))
            @test only(Array(Mantle.storage(live))) == 0
        finally
            Mantle.waitidle(device)
            Mantle.free!(plan)
        end
    finally
        Mantle.retire!(device)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    @testset "WebGPU graph calls from JavaScript and Wasm" test_webgpu_graph_calls()
end
