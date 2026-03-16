@inline function mfadd(
    x::NTuple{1,T},
    y::NTuple{1,T},
    ::Val{1},
) where {T}
    return (x[1] + y[1],)
end


@inline function mfadd(
    x::NTuple{2,T},
    y::NTuple{2,T},
    ::Val{2},
) where {T}
    a, b = two_sum(x[1], y[1])
    c, d = two_sum(x[2], y[2])
    a, c = fast_two_sum(a, c)
    b += d
    b += c
    a, b = fast_two_sum(a, b)
    return (a, b)
end


@inline function mfadd(
    x::NTuple{3,T},
    y::NTuple{3,T},
    ::Val{3},
) where {T}
    a, b = two_sum(x[1], y[1])
    c, d = two_sum(x[2], y[2])
    e, f = two_sum(x[3], y[3])
    a, c = fast_two_sum(a, c)
    b += f
    d, e = two_sum(d, e)
    a, d = fast_two_sum(a, d)
    b, c = two_sum(b, c)
    c += e
    c, d = two_sum(c, d)
    b, c = two_sum(b, c)
    a, b = fast_two_sum(a, b)
    c += d
    b, c = fast_two_sum(b, c)
    a, b = fast_two_sum(a, b)
    b, c = fast_two_sum(b, c)
    return (a, b, c)
end


@inline function mfadd(
    x::NTuple{4,T},
    y::NTuple{4,T},
    ::Val{4},
) where {T}
    a, b = two_sum(x[1], y[1])
    c, d = two_sum(x[2], y[2])
    e, f = two_sum(x[3], y[3])
    g, h = two_sum(x[4], y[4])
    a, c = fast_two_sum(a, c)
    b += h
    d, e = two_sum(d, e)
    f, g = two_sum(f, g)
    b, g = two_sum(b, g)
    c, d = fast_two_sum(c, d)
    e, f = two_sum(e, f)
    a, c = fast_two_sum(a, c)
    d, e = fast_two_sum(d, e)
    b, d = two_sum(b, d)
    c, g = fast_two_sum(c, g)
    e += f
    b, c = two_sum(b, c)
    d, e = two_sum(d, e)
    a, b = fast_two_sum(a, b)
    c, d = two_sum(c, d)
    e += g
    b, c = fast_two_sum(b, c)
    d, e = two_sum(d, e)
    a, b = fast_two_sum(a, b)
    c, d = fast_two_sum(c, d)
    b, c = fast_two_sum(b, c)
    d += e
    a, b = fast_two_sum(a, b)
    c, d = fast_two_sum(c, d)
    b, c = fast_two_sum(b, c)
    c, d = fast_two_sum(c, d)
    return (a, b, c, d)
end


# Generic mfadd for N > 4: @generated pairwise two_sum + full error cascade + renormalization.
# Julia dispatch prefers the hand-optimized NTuple{1..4} methods above for N ≤ 4.
@generated function mfadd(
    x::NTuple{N,T},
    y::NTuple{N,T},
    ::Val{N},
) where {N,T}
    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))

    # Phase 1: Pairwise two_sum on corresponding components
    for i in 1:N
        push!(body, :(($(Symbol("s", i)), $(Symbol("e", i))) = two_sum(x[$i], y[$i])))
    end

    # Phase 2: Cascade errors into sums
    # Add last error directly (no further cascade possible)
    push!(body, :($(Symbol("s", N)) += $(Symbol("e", N))))

    # First-level cascade: merge e_i into s_{i+1} via two_sum
    for i in 1:N-1
        push!(body, :(($(Symbol("s", i + 1)), $(Symbol("e", i))) = two_sum($(Symbol("s", i + 1)), $(Symbol("e", i)))))
    end

    # Second-level cascade: residuals from above into s_{i+2}
    for i in 1:N-2
        push!(body, :(($(Symbol("s", i + 2)), $(Symbol("e", i))) = two_sum($(Symbol("s", i + 2)), $(Symbol("e", i)))))
    end

    # Third-level and beyond: accumulate (diminishing returns)
    for depth in 3:N-1
        for i in 1:N-depth
            push!(body, :($(Symbol("s", i + depth)) += $(Symbol("e", i))))
        end
    end

    # Phase 3: Renormalization — N left-to-right fast_two_sum sweeps
    for _pass in 1:N
        for i in 1:N-1
            push!(body, :(($(Symbol("s", i)), $(Symbol("s", i + 1))) = fast_two_sum($(Symbol("s", i)), $(Symbol("s", i + 1)))))
        end
    end

    tuple_terms = [Symbol("s", i) for i in 1:N]
    push!(body, :($(Expr(:tuple, tuple_terms...))))
    return Expr(:block, body...)
end
