"""
ScaledFloat16x{N}: Extended-precision type using N Float16 mantissas with a
shared exponent. Avoids Float16's exponent range exhaustion by storing each
mantissa near 1.0 and tracking the exponent implicitly.

GPU-compatible: all operations use @generated functions (no closures),
unsafe_ldexp (bit manipulation, no libm), and only Float16/Float32 operations.

Effective precision: N * 11 - (N-1) bits
  N=4: 41 bits (beats Float32)
  N=6: 61 bits (beats Float64)
"""


const _SF16_P = 11  # Float16 precision bits


############################################################## TYPE DEFINITION


struct ScaledFloat16x{N} <: AbstractFloat
    base_exp::Int32
    mantissas::NTuple{N,Float16}
    @inline ScaledFloat16x{N}(e::Int32, m::NTuple{N,Float16}) where {N} = new(e, m)
end

const _SF16 = ScaledFloat16x

const ScaledFloat16x2 = ScaledFloat16x{2}
const ScaledFloat16x4 = ScaledFloat16x{4}
const ScaledFloat16x6 = ScaledFloat16x{6}
const ScaledFloat16x8 = ScaledFloat16x{8}

export ScaledFloat16x, ScaledFloat16x2, ScaledFloat16x4,
    ScaledFloat16x6, ScaledFloat16x8


########################################## GPU-SAFE PRIMITIVES


# GPU-safe 2^n for Float32 (no libm, pure bit manipulation)
# Valid for n in [-126, 127]. For safety, clamps to this range.
@inline function _gpu_exp2_f32(n::Int32)::Float32
    biased = n + Int32(127)
    biased = max(Int32(1), min(biased, Int32(254)))  # clamp to valid range
    reinterpret(Float32, biased << Int32(23))
end

# GPU-safe scaling: multiply Float16 by 2^n, result as Float32
# Uses Float32 intermediate to avoid Float16 exponent overflow
@inline function _gpu_scale(m::Float16, n::Int32)::Float32
    Float32(m) * _gpu_exp2_f32(n)
end


########################################## FLOAT32 EXPANSION CONVERSIONS


# Convert ScaledFloat16x{N} to NTuple{N, Float32} with true-valued components.
# Each mantissa is promoted to Float32 and scaled by its position exponent.
# Result is a Float32 expansion suitable for mfadd/mfmul.
@generated function _sf16_to_f32_expansion(x::_SF16{N}) where {N}
    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))
    for i in 1:N
        shift = (i - 1) * _SF16_P
        push!(body, :($(Symbol("f", i)) = _gpu_scale(x.mantissas[$i], x.base_exp - Int32($shift))))
    end
    tuple_terms = [Symbol("f", i) for i in 1:N]
    push!(body, :($(Expr(:tuple, tuple_terms...))))
    return Expr(:block, body...)
end

# Convert NTuple{N, Float32} (Float32 expansion) back to ScaledFloat16x{N}.
# Uses greedy extraction with lossless cascading: extract Float16 from leading
# component, use two_sum to cascade residual without destroying lower components.
@generated function _f32_expansion_to_sf16(::Type{_SF16{N}}, vals::NTuple{N,Float32}) where {N}
    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))

    # Copy expansion values to mutable variables
    for i in 1:N
        push!(body, :($(Symbol("r", i)) = vals[$i]))
    end

    # Get base exponent from leading component
    push!(body, :(base_exp = iszero(r1) ? Int32(0) : Int32(exponent(r1))))

    # Extract each Float16 mantissa via greedy extraction
    mantissa_syms = [Symbol("m", i) for i in 1:N]
    for i in 1:N
        ri = Symbol("r", i)
        mi = mantissa_syms[i]
        target_shift = (i - 1) * _SF16_P

        push!(body, quote
            target_exp = base_exp - Int32($target_shift)
            scale_down = _gpu_exp2_f32(-target_exp)
            scaled = $ri * scale_down
            $mi = Float16(scaled)
            # Compute residual in Float32
            scale_up = _gpu_exp2_f32(target_exp)
            residual = $ri - Float32($mi) * scale_up
        end)

        # Cascade residual into next components using two_sum to preserve
        # lower components' information (plain += would destroy them)
        if i < N
            ri_next = Symbol("r", i + 1)
            if i + 1 < N
                carry = Symbol("carry_", i)
                push!(body, :(($ri_next, $carry) = two_sum(residual, $ri_next)))
                # Propagate carry further down
                for j in (i+2):N
                    rj = Symbol("r", j)
                    if j < N
                        carry_next = Symbol("carry_", i, "_", j)
                        push!(body, :(($rj, $carry_next) = two_sum($rj, $carry)))
                        carry = carry_next
                    else
                        push!(body, :($rj += $carry))
                    end
                end
            else
                push!(body, :($ri_next += residual))
            end
        end
    end

    tuple_expr = Expr(:tuple, mantissa_syms...)
    push!(body, :(_SF16{$N}(base_exp, $tuple_expr)))
    return Expr(:block, body...)
end


############################################### GPU-SAFE CONVERSION TO FLOAT


# Convert ScaledFloat16x to Float64 — @generated to avoid closures
@generated function _sf16_to_f64(x::_SF16{N}) where {N}
    terms = [:(Float64(x.mantissas[$i]) * Float64(_gpu_exp2_f32(x.base_exp - Int32($((i-1) * _SF16_P))))) for i in 1:N]
    folded = terms[1]
    for i in 2:N
        folded = :($folded + $(terms[i]))
    end
    return quote
        @inline
        $folded
    end
end

@inline Base.Float64(x::_SF16{N}) where {N} = _sf16_to_f64(x)
@inline Base.Float32(x::_SF16{N}) where {N} = Float32(_sf16_to_f64(x))
@inline Base.Float16(x::_SF16{N}) where {N} = Float16(_sf16_to_f64(x))
# Direct BigFloat conversion — preserves all bits beyond Float64 precision
@generated function _sf16_to_bigfloat(x::_SF16{N}) where {N}
    terms = [:(BigFloat(x.mantissas[$i]) * BigFloat(2)^(x.base_exp - Int32($((i-1) * _SF16_P)))) for i in 1:N]
    folded = terms[1]
    for i in 2:N
        folded = :($folded + $(terms[i]))
    end
    return quote $folded end
end
@inline Base.BigFloat(x::_SF16{N}) where {N} = _sf16_to_bigfloat(x)


############################################### GPU-SAFE CONVERSION FROM FLOAT


# GPU-safe conversion pipeline (Float64 -> Float32 -> ScaledFloat16x)
# Uses Float32 for intermediates because GPU natively handles it
@generated function _f64_to_sf16(::Type{_SF16{N}}, x::Float64) where {N}
    body = Expr[]
    # Get base exponent using Float32 exponent to avoid Float64 fallback on GPU
    push!(body, :(x32 = Float32(x)))
    push!(body, :(base_exp = iszero(x32) ? Int32(0) : Int32(exponent(x32))))
    push!(body, :(residual = x))
    
    mantissa_syms = [Symbol("m_", i) for i in 1:N]
    for i in 1:N
        target_shift = (i - 1) * _SF16_P
        mi = mantissa_syms[i]
        
        # Calculate scaling factor 2^(-target_exp) as a Float32
        # Then multiply residual by it, extract Float16, and subtract
        push!(body, quote
            if iszero(residual) || !isfinite(residual)
                $mi = iszero(residual) ? Float16(0) : (isinf(residual) ? Float16(residual) : Float16(NaN))
            else
                target_exp = base_exp - Int32($target_shift)
                # Scale residual into the [1, 2) range using Float64 multiplication (host/device safe if just `*`)
                # Note: GPU kernels don't usually call this constructor directly, but we want it safe.
                scale_factor = _gpu_exp2_f32(-target_exp)
                scaled = Float32(residual) * scale_factor
                $mi = Float16(scaled)
                
                # Subtract the extracted Float16 portion
                unscale_factor = Float64(_gpu_exp2_f32(target_exp))
                residual -= Float64($mi) * unscale_factor
            end
        end)
    end
    tuple_expr = Expr(:tuple, mantissa_syms...)
    push!(body, :(_SF16{$N}(base_exp, $tuple_expr)))
    return Expr(:block, :($(Expr(:meta, :inline))), body...)
end

@inline _SF16{N}(x::Float64) where {N} = _f64_to_sf16(_SF16{N}, x)
@inline _SF16{N}(x::Float32) where {N} = _SF16{N}(Float64(x))
@inline _SF16{N}(x::Float16) where {N} = _SF16{N}(Float64(x))
@inline _SF16{N}(x::Integer) where {N} = _SF16{N}(Float64(x))
@inline _SF16{N}(x::AbstractFloat) where {N} = _SF16{N}(Float64(x))
@inline _SF16{N}(x::_SF16{N}) where {N} = x
@inline _SF16{M}(x::_SF16{N}) where {M,N} = _SF16{M}(Float64(x))


############################################################### GPU-SAFE ARITHMETIC
# Strategy: Convert SF16x{N} to NTuple{N, Float32} expansion (true-valued),
# use error-free two_sum/two_prod cascades on Float32 tuples,
# then convert back via greedy Float16 extraction. No Float64 anywhere.
#
# For N≤4: uses optimized mfadd/mfmul from MultiFloats.jl
# For N>4: uses @generated generic cascades (works for any N)


# Generic addition cascade for arbitrary N Float32 expansions.
# Algorithm: pairwise two_sum, cascade errors, renormalize.
@generated function _f32_add_generic(x::NTuple{N,Float32}, y::NTuple{N,Float32}) where {N}
    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))

    # Step 1: Pairwise two_sum on corresponding limbs
    for i in 1:N
        push!(body, :(($(Symbol("s", i)), $(Symbol("e", i))) = two_sum(x[$i], y[$i])))
    end

    # Step 2: Cascade errors into next sum
    for i in 1:N-1
        push!(body, :(($(Symbol("s", i + 1)), $(Symbol("t", i))) = two_sum($(Symbol("s", i + 1)), $(Symbol("e", i)))))
    end
    # Accumulate remaining small errors
    for i in 1:N-2
        push!(body, :($(Symbol("s", i + 2)) += $(Symbol("t", i))))
    end

    # Step 3: Renormalize with fast_two_sum passes (top-down, repeated for stability)
    for _pass in 1:3
        for i in 1:N-1
            push!(body, :(($(Symbol("s", i)), $(Symbol("s", i + 1))) = fast_two_sum($(Symbol("s", i)), $(Symbol("s", i + 1)))))
        end
    end

    tuple_terms = [Symbol("s", i) for i in 1:N]
    push!(body, :($(Expr(:tuple, tuple_terms...))))
    return Expr(:block, body...)
end

# Generic multiplication cascade for arbitrary N Float32 expansions.
# Computes cross-products two_prod(x[i], y[j]) where i+j-1 ≤ N,
# uses two_sum for lossless accumulation, then renormalizes.
@generated function _f32_mul_generic(x::NTuple{N,Float32}, y::NTuple{N,Float32}) where {N}
    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))

    # Initialize result accumulators
    for k in 1:N
        push!(body, :($(Symbol("r", k)) = zero(Float32)))
    end

    # Compute cross-products grouped by result position.
    # For position k: all (i,j) where i+j-1 = k.
    # Use two_sum for lossless accumulation, cascade errors downward.
    for k in 1:N
        for i in 1:k
            j = k - i + 1
            if i <= N && j <= N
                if k < N
                    pname = Symbol("p_", k, "_", i)
                    ename = Symbol("e_", k, "_", i)
                    # Exact product
                    push!(body, :(($pname, $ename) = two_prod(x[$i], y[$j])))
                    # Lossless accumulation into r[k] via two_sum
                    carry = Symbol("c_", k, "_", i)
                    push!(body, :(($(Symbol("r", k)), $carry) = two_sum($(Symbol("r", k)), $pname)))
                    # Cascade both carry and product error to next position
                    push!(body, :($(Symbol("r", k + 1)) += $carry + $ename))
                else
                    # Last position: don't track error
                    push!(body, :($(Symbol("r", k)) += one_prod(x[$i], y[$j])))
                end
            end
        end
    end

    # Renormalize with multiple fast_two_sum passes
    for _pass in 1:3
        for i in 1:N-1
            push!(body, :(($(Symbol("r", i)), $(Symbol("r", i + 1))) = fast_two_sum($(Symbol("r", i)), $(Symbol("r", i + 1)))))
        end
    end

    tuple_terms = [Symbol("r", i) for i in 1:N]
    push!(body, :($(Expr(:tuple, tuple_terms...))))
    return Expr(:block, body...)
end

# GPU-safe addition: uses mfadd for all N
# N≤4: hand-optimized methods in mfadd.jl, N>4: @generated generic in mfadd.jl
@inline function _sf16_add(a::_SF16{N}, b::_SF16{N}) where {N}
    a_f32 = _sf16_to_f32_expansion(a)
    b_f32 = _sf16_to_f32_expansion(b)
    result = mfadd(a_f32, b_f32, Val{N}())
    _f32_expansion_to_sf16(_SF16{N}, result)
end

# GPU-safe multiplication: uses mfmul for all N
# N≤4: hand-optimized methods in mfmul.jl, N>4: @generated generic in mfmul.jl
@inline function _sf16_mul(a::_SF16{N}, b::_SF16{N}) where {N}
    a_f32 = _sf16_to_f32_expansion(a)
    b_f32 = _sf16_to_f32_expansion(b)
    result = mfmul(a_f32, b_f32, Val{N}())
    _f32_expansion_to_sf16(_SF16{N}, result)
end

@inline Base.:+(a::_SF16{N}, b::_SF16{N}) where {N} = _sf16_add(a, b)
@inline Base.:-(a::_SF16{N}, b::_SF16{N}) where {N} = _sf16_add(a, -b)
@inline Base.:*(a::_SF16{N}, b::_SF16{N}) where {N} = _sf16_mul(a, b)
@generated function Base.:/(a::_SF16{N}, b::_SF16{N}) where {N}
    # Division via reciprocal Newton iteration in Float32 expansion space.
    # Computes 1/b via x_{n+1} = x_n * (2 - b * x_n), then a/b = a * (1/b).
    # Quadratic convergence: each iteration DOUBLES the bits (~24 → 48 → 96 → 192).
    # All work in NTuple{N,Float32}; converts to SF16x only at the end.
    target_bits = N * _SF16_P - (N - 1)
    # Initial 1/b_f32[1] has ~_SF16_P bits accuracy (Float16-precision leading limb)
    n_iters = max(1, ceil(Int, log2(target_bits / _SF16_P)))

    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))

    push!(body, :(b_f32 = _sf16_to_f32_expansion(b)))
    push!(body, :(a_f32 = _sf16_to_f32_expansion(a)))

    # Initial reciprocal estimate: 1/b[1] in first limb
    init_terms = [i == 1 ? :(one(Float32) / b_f32[1]) : :(zero(Float32)) for i in 1:N]
    push!(body, :(x_f32 = $(Expr(:tuple, init_terms...))))

    # Constant 2.0 as Float32 expansion
    two_terms = [i == 1 ? :(Float32(2)) : :(zero(Float32)) for i in 1:N]
    two_expr = Expr(:tuple, two_terms...)

    # Newton iterations for reciprocal: x = x * (2 - b * x)
    for iter in 1:n_iters
        bx_sym = Symbol("bx_", iter)
        neg_bx_sym = Symbol("neg_bx_", iter)
        diff_sym = Symbol("diff_", iter)

        # b * x
        push!(body, :($bx_sym = mfmul(b_f32, x_f32, Val($N))))

        # 2 - b*x
        neg_terms = [:(-(($bx_sym)[$i])) for i in 1:N]
        push!(body, :($neg_bx_sym = $(Expr(:tuple, neg_terms...))))
        push!(body, :($diff_sym = mfadd($two_expr, $neg_bx_sym, Val($N))))

        # x = x * (2 - b*x)
        push!(body, :(x_f32 = mfmul(x_f32, $diff_sym, Val($N))))
    end

    # a/b = a * (1/b)
    push!(body, :(q_f32 = mfmul(a_f32, x_f32, Val($N))))

    # Convert final result to SF16x
    push!(body, :(return _f32_expansion_to_sf16(_SF16{$N}, q_f32)))
    return Expr(:block, body...)
end

@inline Base.abs(x::_SF16{N}) where {N} = signbit(x) ? -x : x

# GPU-safe negation — @generated to avoid closure
@generated function _sf16_neg(x::_SF16{N}) where {N}
    neg_terms = [:(-(x.mantissas[$i])) for i in 1:N]
    tuple_expr = Expr(:tuple, neg_terms...)
    return quote
        @inline
        _SF16{$N}(x.base_exp, $tuple_expr)
    end
end

# Override the closure-based negation
@inline Base.:-(x::_SF16{N}) where {N} = _sf16_neg(x)




################################################################# COMPARISON


# Compare via Float32 expansions (lexicographic, high to low) — no Float64
@generated function _sf16_compare(a::_SF16{N}, b::_SF16{N}) where {N}
    body = Expr[]
    push!(body, :($(Expr(:meta, :inline))))
    push!(body, :(a_f32 = _sf16_to_f32_expansion(a)))
    push!(body, :(b_f32 = _sf16_to_f32_expansion(b)))
    for i in 1:N
        push!(body, quote
            if a_f32[$i] != b_f32[$i]
                return a_f32[$i] < b_f32[$i] ? -1 : 1
            end
        end)
    end
    push!(body, :(return 0))
    return Expr(:block, body...)
end

@inline Base.:(==)(a::_SF16{N}, b::_SF16{N}) where {N} = _sf16_compare(a, b) == 0
@inline Base.:(<)(a::_SF16{N}, b::_SF16{N}) where {N} = _sf16_compare(a, b) < 0
@inline Base.:(<=)(a::_SF16{N}, b::_SF16{N}) where {N} = _sf16_compare(a, b) <= 0

@inline Base.hash(x::_SF16{N}, h::UInt) where {N} = hash(_sf16_to_f32_expansion(x), h)


############################################################### CONSTANTS




@inline Base.one(::Type{_SF16{N}}) where {N} = _SF16{N}(1.0)
@inline Base.one(::_SF16{N}) where {N} = one(_SF16{N})

# GPU-safe zero — @generated
@generated function _sf16_zero(::Type{_SF16{N}}) where {N}
    zeros = [:(Float16(0)) for _ in 1:N]
    tuple_expr = Expr(:tuple, zeros...)
    return quote
        @inline
        _SF16{$N}(Int32(0), $tuple_expr)
    end
end
@inline Base.zero(::Type{_SF16{N}}) where {N} = _sf16_zero(_SF16{N})


######################################################### FLOATING-POINT PROPS


@inline Base.eps(::Type{_SF16{N}}) where {N} =
    _SF16{N}(Float64(_gpu_exp2_f32(Int32(-(N * _SF16_P - (N - 1) - 1)))))

@static if isdefined(Base, :_precision_with_base_2)
    @inline Base._precision_with_base_2(::Type{_SF16{N}}) where {N} =
        N * _SF16_P - (N - 1)
elseif isdefined(Base, :_precision)
    @inline Base._precision(::Type{_SF16{N}}) where {N} =
        N * _SF16_P - (N - 1)
else
    @inline Base.precision(::Type{_SF16{N}}) where {N} =
        N * _SF16_P - (N - 1)
end

@inline Base.floatmin(::Type{_SF16{N}}) where {N} = _SF16{N}(Float64(floatmin(Float16)))
@inline Base.floatmax(::Type{_SF16{N}}) where {N} = _SF16{N}(Float64(floatmax(Float16)))
@inline Base.typemin(::Type{_SF16{N}}) where {N} = _SF16{N}(-Inf)
@inline Base.typemax(::Type{_SF16{N}}) where {N} = _SF16{N}(Inf)

@inline Base.eltype(::Type{_SF16{N}}) where {N} = Float16


############################################################ CLASSIFICATION


@inline Base.signbit(x::_SF16{N}) where {N} = signbit(first(x.mantissas))
@inline Base.isfinite(x::_SF16{N}) where {N} = isfinite(first(x.mantissas))
@inline Base.isinf(x::_SF16{N}) where {N} = isinf(first(x.mantissas))
@inline Base.isnan(x::_SF16{N}) where {N} = isnan(first(x.mantissas))
@inline Base.issubnormal(x::_SF16{N}) where {N} = issubnormal(first(x.mantissas))

@generated function _sf16_iszero(x::_SF16{N}) where {N}
    checks = [:(iszero(x.mantissas[$i])) for i in 1:N]
    folded = checks[1]
    for i in 2:N
        folded = :($folded & $(checks[i]))
    end
    return quote
        @inline
        $folded
    end
end
@inline Base.iszero(x::_SF16{N}) where {N} = _sf16_iszero(x)


################################################################# SHOW


function Base.show(io::IO, x::_SF16{N}) where {N}
    if isnan(x)
        print(io, "NaN")
    elseif isinf(x)
        print(io, signbit(x) ? "-Inf" : "Inf")
    else
        s = string(_sf16_to_f64(x))
        print(io, s)
    end
end


################################################################ PROMOTION


Base.promote_rule(::Type{_SF16{N}}, ::Type{Float16}) where {N} = _SF16{N}
Base.promote_rule(::Type{_SF16{N}}, ::Type{Float32}) where {N} = _SF16{N}
Base.promote_rule(::Type{_SF16{N}}, ::Type{Float64}) where {N} = _SF16{N}
Base.promote_rule(::Type{_SF16{N}}, ::Type{<:Integer}) where {N} = _SF16{N}

Base.convert(::Type{_SF16{N}}, x::Number) where {N} = _SF16{N}(x)
Base.convert(::Type{_SF16{N}}, x::_SF16{N}) where {N} = x


################################################################ RANDOM NUMBERS


@inline function rand(
    rng::AbstractRNG,
    ::SamplerTrivial{CloseOpen01{_SF16{N}}},
) where {N}
    return _SF16{N}(rand(rng, Float64))
end


################################################################ LINEAR ALGEBRA


@inline Base.abs2(x::_SF16{N}) where {N} = x * x
@inline Base.sqrt(x::_SF16{N}) where {N} =
    _SF16{N}(sqrt(_sf16_to_f64(x)))
@inline Base.muladd(a::_SF16{N}, b::_SF16{N}, c::_SF16{N}) where {N} =
    a * b + c
