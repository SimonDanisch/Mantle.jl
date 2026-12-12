using Mantle, KernelAbstractions

import KernelInterface as KI

function workspace_partial!(parts, a, b, m, chunk)
    i = KI.get_global_id().x
    row, split = mod1(i, m), (i - 1) ÷ m
    total = 0f0
    @inbounds for k in (split * chunk + 1):((split + 1) * chunk)
        total = muladd(a[row, k], b[k], total)
    end
    @inbounds parts[i] = total
    return nothing
end

function workspace_merge!(out, parts, m, splits)
    i = KI.get_global_id().x
    total = 0f0
    @inbounds for s in 0:splits-1
        total += parts[i + s * m]
    end
    @inbounds out[i] = total
    return nothing
end

@noinline function with_split_programs(f, backend; workspace=nothing)
    M,K = 256,1024
    A = Mantle.devicearray(backend,ones(Float32,M,K))
    A2 = Mantle.devicearray(backend,fill(2f0,M,K))
    B = Mantle.devicearray(backend,ones(Float32,K))
    C = Mantle.devicearray(backend,zeros(Float32,M))
    C2 = Mantle.devicearray(backend,zeros(Float32,M))
    S = 4
    function launches(c, a)
        parts = workspace === nothing ? Mantle.splitscratch(backend, c, M, 1, S) :
                                       workspace(backend, c, M, 1, S)
        return (Mantle.ArrayLaunch(workspace_partial!, (parts, a, B, M, K ÷ S), M * S, 64),
                Mantle.ArrayLaunch(workspace_merge!, (c, parts, M, S), M, 64))
    end
    first = launches(C, A)
    second = launches(C2, A2)
    state = (;outputs=(C,C2),expected=(fill(Float32(K),M),fill(Float32(2K),M)),
             workspaces=(first[1].args[1],second[1].args[1]),
             launches=(first[1],second[1],first[2],second[2]))
    try
        return f(state)
    finally
        KernelAbstractions.synchronize(backend)
        foreach(Mantle.unsafe_free!,(A,A2,B,C,C2))
    end
end
