defmodule NxSignal.LTI do
  @moduledoc """
  Conversions between representations of discrete-time linear time-invariant
  (LTI) systems.

  A filter can be written as a transfer function, with numerator `b` and
  denominator `a`; as zeros, poles and gain; as a state-space system
  $(A, B, C, D)$; or as a cascade of second-order sections (SOS), each row
  `[b0, b1, b2, a0, a1, a2]`.

  `tf2ss/2` and `sos2tf/1` take tensors and work inside `defn`.
  `zpk2tf/4` and `zpk2sos/4` take the zeros and poles as lists, because
  pairing roots depends on their values. They are design-time functions,
  like `NxSignal.Filters.firwin/3`.

  `tf2zpk` is not provided: it needs polynomial roots, and Nx has no general
  eigenvalue solver yet.
  """
  import Nx.Defn

  @doc """
  Converts a transfer function to state-space form.

  `b` and `a` are the numerator and denominator in descending powers, as
  scipy's `tf2ss`: a shorter `b` is padded with zeros on the left. Returns
  `{a, b, c, d}` in controllable canonical form, matching scipy, with shapes
  `{k, k}`, `{k, 1}`, `{1, k}` and `{1, 1}`, where `k = Nx.size(a) - 1`.

  The filters in `NxSignal.Filters` use the transpose of this system
  (the observable form of direct form II transposed), so that their state
  is the same as scipy's `zi`.

  ## Examples

      iex> {a, b, c, d} = NxSignal.LTI.tf2ss(Nx.tensor([1.0, 3.0, 3.0]), Nx.tensor([1.0, 2.0, 1.0]))
      iex> a
      #Nx.Tensor<
        f32[2][2]
        [
          [-2.0, -1.0],
          [1.0, 0.0]
        ]
      >
      iex> b
      #Nx.Tensor<
        f32[2][1]
        [
          [1.0],
          [0.0]
        ]
      >
      iex> c
      #Nx.Tensor<
        f32[1][2]
        [
          [1.0, 2.0]
        ]
      >
      iex> d
      #Nx.Tensor<
        f32[1][1]
        [
          [1.0]
        ]
      >
  """
  @doc type: :lti
  defn tf2ss(b, a) do
    {b, a} = tf2ss_normalize(b, a)
    k = Nx.axis_size(a, 0) - 1
    a_tail = a[1..-1//1]
    rows = Nx.iota({k, k}, axis: 0)
    cols = Nx.iota({k, k}, axis: 1)

    state_matrix =
      Nx.select(rows == 0, Nx.new_axis(-a_tail, 0), 0) + Nx.select(rows == cols + 1, 1, 0)

    input_matrix = Nx.select(Nx.iota({k, 1}) == 0, 1, 0) |> Nx.as_type(Nx.type(a))
    output_matrix = Nx.new_axis(b[1..-1//1] - a_tail * b[0], 0)

    {state_matrix, input_matrix, output_matrix, Nx.reshape(b[0], {1, 1})}
  end

  deftransformp tf2ss_normalize(b, a) do
    num_b = Nx.axis_size(b, 0)
    num_a = Nx.axis_size(a, 0)

    cond do
      num_b > num_a ->
        raise ArgumentError,
              "improper transfer function: b has #{num_b} coefficients and a has #{num_a}"

      num_a == 1 ->
        raise ArgumentError,
              "a pure gain (a has one coefficient) has no state; Nx cannot represent the empty matrices"

      true ->
        type = Nx.Type.merge(Nx.type(b), Nx.type(a)) |> Nx.Type.to_floating()
        b = b |> Nx.as_type(type) |> Nx.pad(0, [{num_a - num_b, 0, 0}])
        a = Nx.as_type(a, type)
        a0 = a[0]
        {Nx.divide(b, a0), Nx.divide(a, a0)}
    end
  end

  @doc """
  Converts second-order sections to a transfer function.

  `sos` has shape `{l, 6}`, each row `[b0, b1, b2, a0, a1, a2]`. Returns
  `{b, a}`, the products of the sections' numerators and denominators,
  each of length `2 * l + 1`.

  ## Examples

      iex> sos = Nx.tensor([[1.0, 1.0, 0.0, 1.0, -0.5, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0, 0.25]])
      iex> {b, a} = NxSignal.LTI.sos2tf(sos)
      iex> b
      #Nx.Tensor<
        f32[5]
        [1.0, 1.0, 0.0, 0.0, 0.0]
      >
      iex> a
      #Nx.Tensor<
        f32[5]
        [1.0, -0.5, 0.25, -0.125, 0.0]
      >
  """
  @doc type: :lti
  defn sos2tf(sos) do
    num_sections = Nx.axis_size(sos, 0)
    sos = Nx.as_type(sos, Nx.Type.to_floating(Nx.type(sos)))
    one = Nx.select(Nx.iota({2 * num_sections + 1}) == 0, 1, 0) |> Nx.as_type(Nx.type(sos))

    {_, b, a, _} =
      while {i = 0, b = one, a = one, sos}, i < num_sections do
        {i + 1, multiply_by_quadratic(b, sos[[i, 0..2]]),
         multiply_by_quadratic(a, sos[[i, 3..5]]), sos}
      end

    {b, a}
  end

  defnp multiply_by_quadratic(poly, coeffs) do
    n = Nx.axis_size(poly, 0)
    shifted_once = Nx.pad(poly[0..(n - 2)], 0, [{1, 0, 0}])
    shifted_twice = Nx.pad(poly[0..(n - 3)], 0, [{2, 0, 0}])
    coeffs[0] * poly + coeffs[1] * shifted_once + coeffs[2] * shifted_twice
  end

  @doc """
  Converts zeros, poles and gain to a transfer function.

  `zeros` and `poles` are lists of numbers or `Complex` numbers; an empty
  list means none. Complex roots must come in conjugate pairs. `gain` is a
  number. Returns `{b, a}` in descending powers, with lengths
  `length(zeros) + 1` and `length(poles) + 1`.

  ## Options

    * `:type` - the output type. Defaults to `{:f, 32}`.

  ## Examples

      iex> {b, a} = NxSignal.LTI.zpk2tf([-1.0], [Complex.new(0.0, 0.5), Complex.new(0.0, -0.5)], 2.0)
      iex> b
      #Nx.Tensor<
        f32[2]
        [2.0, 2.0]
      >
      iex> a
      #Nx.Tensor<
        f32[3]
        [1.0, 0.0, 0.25]
      >
  """
  @doc type: :lti
  deftransform zpk2tf(zeros, poles, gain, opts \\ []) do
    opts = Keyword.validate!(opts, type: {:f, 32})
    zeros = to_roots!(zeros, "zeros")
    poles = to_roots!(poles, "poles")
    validate_gain!(gain)

    b = zeros |> paired_roots!("zeros") |> with_conjugates() |> poly() |> Enum.map(&(&1 * gain))
    a = poles |> paired_roots!("poles") |> with_conjugates() |> poly()

    {Nx.tensor(b, type: opts[:type]), Nx.tensor(a, type: opts[:type])}
  end

  @doc """
  Converts zeros, poles and gain to second-order sections.

  Follows scipy's `zpk2sos` with its default pairing for digital filters,
  `"nearest"`: each pole, starting from those closest to the unit circle,
  is paired with its nearest zeros, and the sections are ordered so that the
  poles closest to the unit circle come last. The gain goes into the first
  section.

  `zeros` and `poles` are lists of numbers or `Complex` numbers; complex
  roots must come in conjugate pairs. Returns a tensor of shape `{l, 6}`,
  each row `[b0, b1, b2, a0, a1, a2]`.

  ## Options

    * `:type` - the output type. Defaults to `{:f, 32}`.

  ## Examples

      iex> NxSignal.LTI.zpk2sos([-1.0, -1.0], [0.5, -0.25], 0.5)
      #Nx.Tensor<
        f32[1][6]
        [
          [0.5, 1.0, 0.5, 1.0, -0.25, -0.125]
        ]
      >
  """
  @doc type: :lti
  deftransform zpk2sos(zeros, poles, gain, opts \\ []) do
    opts = Keyword.validate!(opts, type: {:f, 32})
    zeros = to_roots!(zeros, "zeros")
    poles = to_roots!(poles, "poles")
    validate_gain!(gain)

    sections =
      if zeros == [] and poles == [] do
        [[gain * 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
      else
        zpk2sos_nearest(zeros, poles, gain)
      end

    Nx.tensor(sections, type: opts[:type])
  end

  defp zpk2sos_nearest(zeros, poles, gain) do
    num_zeros = length(zeros)
    num_poles = length(poles)
    poles = poles ++ List.duplicate({0.0, 0.0}, max(num_zeros - num_poles, 0))
    zeros = zeros ++ List.duplicate({0.0, 0.0}, max(num_poles - num_zeros, 0))
    num_roots = max(num_zeros, num_poles)
    num_sections = div(num_roots + 1, 2)

    {zeros, poles} =
      if rem(num_roots, 2) == 1 do
        {zeros ++ [{0.0, 0.0}], poles ++ [{0.0, 0.0}]}
      else
        {zeros, poles}
      end

    zeros = paired_roots!(zeros, "zeros")
    poles = paired_roots!(poles, "poles")

    {[first | rest], [], []} =
      Enum.reduce(1..num_sections, {[], zeros, poles}, fn _, {sections, zeros, poles} ->
        {section, zeros, poles} = next_section(zeros, poles)
        {[section | sections], zeros, poles}
      end)

    {first_b, first_a} = Enum.split(first, 3)
    [Enum.map(first_b, &(&1 * gain)) ++ first_a | rest]
  end

  # Takes the pole closest to the unit circle and pairs it, as scipy does.
  defp next_section(zeros, poles) do
    {p1, poles} = pop_at(poles, worst_index(poles))
    real_poles_left = Enum.count(poles, &real?/1)

    cond do
      real?(p1) and real_poles_left == 0 ->
        {z1, zeros} = pop_at(zeros, nearest_index(zeros, p1, :real))
        {section([z1, {0.0, 0.0}], [p1, {0.0, 0.0}]), zeros, poles}

      length(poles) + 1 == length(zeros) and not real?(p1) and real_poles_left == 1 and
          Enum.count(zeros, &real?/1) == 1 ->
        {z1, zeros} = pop_at(zeros, nearest_index(zeros, p1, :complex))
        {section([z1, conj(z1)], [p1, conj(p1)]), zeros, poles}

      true ->
        {p2, poles} =
          if real?(p1) do
            real_indices = poles |> Enum.with_index() |> Enum.filter(&real?(elem(&1, 0)))
            {_, index} = Enum.min_by(real_indices, fn {p, _} -> unit_circle_distance(p) end)
            pop_at(poles, index)
          else
            {conj(p1), poles}
          end

        pair_zeros(zeros, p1, p2, poles)
    end
  end

  defp pair_zeros([], p1, p2, poles), do: {section([], [p1, p2]), [], poles}

  defp pair_zeros(zeros, p1, p2, poles) do
    {z1, zeros} = pop_at(zeros, nearest_index(zeros, p1, :any))

    cond do
      not real?(z1) ->
        {section([z1, conj(z1)], [p1, p2]), zeros, poles}

      zeros == [] ->
        {section([z1], [p1, p2]), zeros, poles}

      true ->
        {z2, zeros} = pop_at(zeros, nearest_index(zeros, p1, :real))
        {section([z1, z2], [p1, p2]), zeros, poles}
    end
  end

  defp section(zeros, poles) do
    b = poly(zeros)
    a = poly(poles)
    List.duplicate(0.0, 3 - length(b)) ++ b ++ List.duplicate(0.0, 3 - length(a)) ++ a
  end

  defp worst_index(roots) do
    {_, index} =
      roots |> Enum.with_index() |> Enum.min_by(fn {r, _} -> unit_circle_distance(r) end)

    index
  end

  defp unit_circle_distance(root), do: abs(1 - cabs(root))

  defp nearest_index(roots, target, which) do
    {_, index} =
      roots
      |> Enum.with_index()
      |> Enum.sort_by(fn {r, _} -> cabs(csub(r, target)) end)
      |> Enum.find(fn {r, _} ->
        case which do
          :any -> true
          :real -> real?(r)
          :complex -> not real?(r)
        end
      end)

    index
  end

  defp pop_at(list, index), do: {Enum.at(list, index), List.delete_at(list, index)}

  # Splits roots into one of each conjugate pair (positive imaginary part, as
  # their average) followed by the real roots, both sorted by real part, as
  # scipy's _cplxreal. Raises if a complex root has no conjugate.
  defp paired_roots!(roots, name) do
    tol = 100 * 2.220446049250313e-16
    {reals, complexes} = Enum.split_with(roots, fn {_, im} = r -> abs(im) <= tol * cabs(r) end)
    {positive, negative} = Enum.split_with(complexes, fn {_, im} -> im > 0 end)

    {pairs, unmatched} =
      Enum.reduce(positive, {[], negative}, fn zp, {pairs, negative} ->
        target = conj(zp)
        candidates = Enum.with_index(negative)

        case Enum.min_by(candidates, fn {zn, _} -> cabs(csub(zn, target)) end, fn -> nil end) do
          {zn, index} ->
            if cabs(csub(zn, target)) > tol * cabs(zp) do
              raise ArgumentError, "complex #{name} must come in conjugate pairs"
            end

            {re_p, im_p} = zp
            {re_n, im_n} = zn
            {[{(re_p + re_n) / 2, (im_p - im_n) / 2} | pairs], List.delete_at(negative, index)}

          nil ->
            raise ArgumentError, "complex #{name} must come in conjugate pairs"
        end
      end)

    if unmatched != [] do
      raise ArgumentError, "complex #{name} must come in conjugate pairs"
    end

    Enum.sort_by(pairs, fn {re, im} -> {re, im} end) ++
      (reals |> Enum.map(fn {re, _} -> {re, 0.0} end) |> Enum.sort())
  end

  defp poly(roots) do
    roots
    |> Enum.reduce([{1.0, 0.0}], fn r, coeffs ->
      Enum.zip_with(coeffs ++ [{0.0, 0.0}], [{0.0, 0.0} | coeffs], fn c, prev ->
        csub(c, cmul(r, prev))
      end)
    end)
    |> Enum.map(fn {re, _} -> re end)
  end

  defp with_conjugates(roots) do
    Enum.flat_map(roots, fn r -> if real?(r), do: [r], else: [r, conj(r)] end)
  end

  defp to_roots!(roots, name) when is_list(roots) do
    Enum.map(roots, fn
      %Complex{re: re, im: im} when is_number(re) and is_number(im) ->
        {re * 1.0, im * 1.0}

      x when is_number(x) ->
        {x * 1.0, 0.0}

      other ->
        raise ArgumentError, "#{name} must be numbers or Complex numbers, got: #{inspect(other)}"
    end)
  end

  defp to_roots!(roots, name) do
    raise ArgumentError, "#{name} must be a list, got: #{inspect(roots)}"
  end

  defp validate_gain!(gain) when is_number(gain), do: :ok

  defp validate_gain!(gain) do
    raise ArgumentError, "gain must be a number, got: #{inspect(gain)}"
  end

  defp real?({_, im}), do: im == 0.0
  defp conj({re, im}), do: {re, -im}
  defp csub({a, b}, {c, d}), do: {a - c, b - d}
  defp cmul({a, b}, {c, d}), do: {a * c - b * d, a * d + b * c}
  defp cabs({re, im}), do: :math.sqrt(re * re + im * im)
end
