@inline function mfmul(
    x::NTuple{1,T},
    y::NTuple{1,T},
    ::Val{1},
) where {T}
    return (one_prod(x[1], y[1]),)
end


@inline function mfmul(
    x::NTuple{2,T},
    y::NTuple{2,T},
    ::Val{2},
) where {T}
    p00, e00 = two_prod(x[1], y[1])
    p01 = one_prod(x[1], y[2])
    p10 = one_prod(x[2], y[1])
    p01 += p10
    e00 += p01
    p00, e00 = fast_two_sum(p00, e00)
    return (p00, e00)
end


@inline function mfmul(
    x::NTuple{3,T},
    y::NTuple{3,T},
    ::Val{3},
) where {T}
    p00, e00 = two_prod(x[1], y[1])
    p01, e01 = two_prod(x[1], y[2])
    p10, e10 = two_prod(x[2], y[1])
    p02 = one_prod(x[1], y[3])
    p11 = one_prod(x[2], y[2])
    p20 = one_prod(x[3], y[1])
    p01, p10 = two_sum(p01, p10)
    e01 += e10
    p02 += p20
    e00, p01 = two_sum(e00, p01)
    p02 += p11
    p00, e00 = fast_two_sum(p00, e00)
    p01 += p10
    e01 += p02
    p01 += e01
    e00, p01 = two_sum(e00, p01)
    p00, e00 = fast_two_sum(p00, e00)
    e00, p01 = fast_two_sum(e00, p01)
    p00, e00 = fast_two_sum(p00, e00)
    return (p00, e00, p01)
end


@inline function mfmul(
    x::NTuple{4,T},
    y::NTuple{4,T},
    ::Val{4},
) where {T}
    p00, e00 = two_prod(x[1], y[1])
    p01, e01 = two_prod(x[1], y[2])
    p10, e10 = two_prod(x[2], y[1])
    p02, e02 = two_prod(x[1], y[3])
    p11, e11 = two_prod(x[2], y[2])
    p20, e20 = two_prod(x[3], y[1])
    p03 = one_prod(x[1], y[4])
    p12 = one_prod(x[2], y[3])
    p21 = one_prod(x[3], y[2])
    p30 = one_prod(x[4], y[1])
    p01, p10 = two_sum(p01, p10)
    e01, e10 = two_sum(e01, e10)
    p02, p20 = two_sum(p02, p20)
    e02 += e20
    p03 += p30
    p12 += p21
    e00, p01 = two_sum(e00, p01)
    e01, p11 = two_sum(e01, p11)
    e10 += e02
    p20 += e11
    p03 += p12
    p00, e00 = fast_two_sum(p00, e00)
    p01, p10 = fast_two_sum(p01, p10)
    e01, p02 = two_sum(e01, p02)
    e10 += p03
    p11 += p20
    p01, e01 = two_sum(p01, e01)
    p10 += p11
    e10 += p02
    p10 += e01
    p01, p10 = two_sum(p01, p10)
    e00, p01 = two_sum(e00, p01)
    p10 += e10
    p00, e00 = fast_two_sum(p00, e00)
    p01, p10 = two_sum(p01, p10)
    e00, p01 = two_sum(e00, p01)
    p00, e00 = fast_two_sum(p00, e00)
    p01, p10 = fast_two_sum(p01, p10)
    e00, p01 = fast_two_sum(e00, p01)
    p00, e00 = fast_two_sum(p00, e00)
    p01, p10 = fast_two_sum(p01, p10)
    e00, p01 = fast_two_sum(e00, p01)
    p01, p10 = fast_two_sum(p01, p10)
    return (p00, e00, p01, p10)
end


# Generic mfmul for N > 4: @generated cross-product accumulation with full two_sum cascading.
# Julia dispatch prefers the hand-optimized NTuple{1..4} methods above for N ≤ 4.
#
# Key design: carry and error from each cross-product are cascaded SEPARATELY
# through ALL remaining positions using two_sum (exact at every level).
# Only the final position (r_N) uses lossy +=. This prevents the precision
# collapse seen when carry+error are added together (the old `c2 = c1 + e` bug).
@generated function mfmul(
    x::NTuple{N,T},
    y::NTuple{N,T},
    ::Val{N},
) where {N,T}
    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))

    # Initialize result accumulators
    for k in 1:N
        push!(body, :($(Symbol("r", k)) = zero($T)))
    end

    # Compute cross-products grouped by diagonal k (i+j-1 = k)
    for k in 1:N
        for i in 1:k
            j = k - i + 1
            if i <= N && j <= N
                if k < N
                    p = Symbol("p", k, "i", i)
                    e = Symbol("e", k, "i", i)

                    push!(body, :(($p, $e) = two_prod(x[$i], y[$j])))

                    # Accumulate product into r_k (exact via two_sum)
                    carry_sym = Symbol("pc_", k, "i", i)
                    push!(body, :(($(Symbol("r", k)), $carry_sym) = two_sum($(Symbol("r", k)), $p)))

                    # Full cascade of product carry through all remaining positions
                    for d in (k + 1):(N - 1)
                        new_carry = Symbol("pc_", k, "i", i, "d", d)
                        push!(body, :(($(Symbol("r", d)), $new_carry) = two_sum($(Symbol("r", d)), $carry_sym)))
                        carry_sym = new_carry
                    end
                    push!(body, :($(Symbol("r", N)) += $carry_sym))

                    # Full cascade of product error through all remaining positions
                    err_sym = e
                    for d in (k + 1):(N - 1)
                        new_err = Symbol("ec_", k, "i", i, "d", d)
                        push!(body, :(($(Symbol("r", d)), $new_err) = two_sum($(Symbol("r", d)), $err_sym)))
                        err_sym = new_err
                    end
                    push!(body, :($(Symbol("r", N)) += $err_sym))
                else
                    # Last diagonal: no error tracking needed
                    push!(body, :($(Symbol("r", k)) += one_prod(x[$i], y[$j])))
                end
            end
        end
    end

    # Renormalization — N left-to-right fast_two_sum sweeps
    for _pass in 1:N
        for i in 1:N-1
            push!(body, :(($(Symbol("r", i)), $(Symbol("r", i + 1))) = fast_two_sum($(Symbol("r", i)), $(Symbol("r", i + 1)))))
        end
    end

    tuple_terms = [Symbol("r", i) for i in 1:N]
    push!(body, :($(Expr(:tuple, tuple_terms...))))
    return Expr(:block, body...)
end
