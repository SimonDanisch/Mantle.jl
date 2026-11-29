using Test

function write_test_inventory(io::IO, ts::Test.DefaultTestSet, parent = ""; record_passes = true)
    # The subprocess launcher names its testset after the backend.
    label = replace(ts.description, r"^windows \(separate process\): .*" => "windows (separate process)")
    scope = isempty(parent) ? label : parent * " / " * label
    passes = 0
    for result in ts.results
        if result isa Test.DefaultTestSet
            write_test_inventory(io, result, scope; record_passes)
        elseif result isa Test.Broken
            if result.test_type == :mantle_unavailable
                println(io, "unavailable\t", scope, '\t', result.orig_expr)
            elseif result.test_type == :mantle_known
                source, reason = result.orig_expr
                println(io, "known\t", scope, '\t', assertion_site(source), '\t', reason)
            else
                error("Unclassified broken or skipped test in $scope: $(result.orig_expr)")
            end
        elseif result isa Union{Test.Pass,Test.Fail,Test.Error}
            passes += result isa Test.Pass
            println(io, "ran\t", scope, '\t', assertion_site(result.source))
        end
    end
    record_passes && passes != ts.n_passed &&
        error("Test inventory requires JULIA_TEST_RECORD_PASSES=true")
    return nothing
end

# Julia includes checkout paths in the printed form of closures. A source
# location and its multiplicity identify an assertion across runner platforms.
assertion_site(source) = "$(basename(string(source.file))):$(source.line)"
assertion_site(::Nothing) = "<no source>"

function save_test_inventory(name = nothing)
    ts = Test.get_testset()
    dir = get(ENV, "MANTLE_TEST_INVENTORY", "")
    if isempty(dir)
        if any(key -> get(ENV, key, "false") == "true", ("MANTLE_TEST_LAVAPIPE", "MANTLE_TEST_METAL"))
            write_test_inventory(devnull, ts; record_passes = false)
        end
        return nothing
    end
    mkpath(dir)
    file = name === nothing ? tempname(dir; cleanup = false) : joinpath(dir, name)
    open(file * ".tsv", "w") do io
        write_test_inventory(io, ts)
    end
end
