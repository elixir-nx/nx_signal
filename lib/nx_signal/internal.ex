defmodule NxSignal.Internal do
  @moduledoc false
  import Nx.Defn

  @omega 0.56714329040978387299997
  @expn1 0.36787944117144232159553

  deftransform lambert_w(z, k, opts \\ []) do
    opts = Keyword.validate!(opts, tol: 1.0e-8)

    z =
      if Nx.Type.complex?(Nx.type(z)) do
        Nx.as_type(z, :c128)
      else
        Nx.complex(Nx.as_type(z, :f64), 0)
      end

    lambert_w_n(z, k, tol: opts[:tol])
  end

  defnp lambert_w_n(z, k, opts) do
    tol = opts[:tol]

    rz = Nx.real(z)

    cond do
      Nx.is_infinity(rz) and rz > 0 ->
        z + 2.0 * Nx.Constants.pi() * k * Nx.Constants.i()

      Nx.is_infinity(rz) and rz < 0 ->
        -z + 2.0 * Nx.Constants.pi() * k * Nx.Constants.i()

      z == 0 and k == 0 ->
        z

      z == 0 ->
        Nx.Constants.neg_infinity(:f64)

      Nx.equal(z, 1) and k == 0 ->
        @omega

      true ->
        halleys_method(z, k, tol)
    end
  end

  defnp halleys_method(z, k, tol) do
    absz = Nx.abs(z)

    w =
      cond do
        k == 0 ->
          cond do
            Nx.abs(z + @expn1) < 0.3 ->
              lambertw_branchpt(z)

            -1.0 < Nx.real(z) and Nx.real(z) < 1.5 and Nx.abs(Nx.imag(z)) < 1.0 and
                -2.5 * Nx.abs(Nx.imag(z)) - 0.2 < Nx.real(z) ->
              lambertw_pade0(z)

            true ->
              lambertw_asy(z, k)
          end

        k == -1 and absz <= @expn1 and Nx.imag(z) == 0.0 and Nx.real(z) < 0.0 ->
          Nx.log(-Nx.real(z))

        k == -1 ->
          lambertw_asy(z, k)

        true ->
          lambertw_asy(z, k)
      end

    # Halley's Method
    cond do
      Nx.real(w) >= 0 ->
        {w, _} =
          while {w, {z, tol, i = 0}}, i < 100 do
            ew = Nx.exp(-w)
            wewz = w - z * ew
            wn = w - wewz / (w + 1.0 - (w + 2.0) * wewz / (2.0 * w + 2.0))

            if Nx.abs(wn - w) <= tol * Nx.abs(wn) do
              {wn, {z, tol, 100}}
            else
              {wn, {z, tol, i + 1}}
            end
          end

        w

      true ->
        {w, _} =
          while {w, {z, tol, i = 0}}, i < 100 do
            ew = Nx.exp(w)
            wew = w * ew
            wewz = wew - z
            wn = w - wewz / (wew + ew - (w + 2.0) * wewz / (2.0 * w + 2.0))

            if Nx.abs(wn - w) <= tol * Nx.abs(wn) do
              {wn, {z, tol, 100}}
            else
              {wn, {z, tol, i + 1}}
            end
          end

        w
    end
  end

  defnp lambertw_branchpt(z) do
    m_e =
      Nx.Constants.e()

    p = Nx.sqrt(2.0 * (m_e * z + 1.0))

    cevalpoly_2(p, -1.0 / 3.0, 1.0, -1.0)
  end

  defnp lambertw_pade0(z) do
    z * cevalpoly_2(z, 12.85106382978723404255, 12.34042553191489361902, 1.0) /
      cevalpoly_2(z, 32.53191489361702127660, 14.34042553191489361702, 1.0)
  end

  defnp lambertw_asy(z, k) do
    w =
      Nx.log(z) + 2.0 * Nx.Constants.pi() * k * Nx.Constants.i()

    w - Nx.log(w)
  end

  defnp cevalpoly_2(z, c0, c1, c2) do
    s = Nx.abs(z) ** 2
    r = 2 * Nx.real(z)
    b = -s * c0 + c2
    a = r * c0 + c1
    z * a + b
  end

  # Nx's private associative_scan/3 (#893), extended to tuples of tensors.
  # Nx mixes argument orders, which only works for commutative operators;
  # this keeps `fun.(earlier, later)` throughout, as the affine combine needs.
  # Remove it if Nx makes its scan public with container support.
  deftransform associative_scan(elems, fun) when is_tuple(elems) do
    elems
    |> Tuple.to_list()
    |> do_associative_scan(fn earlier, later ->
      earlier |> List.to_tuple() |> fun.(List.to_tuple(later)) |> Tuple.to_list()
    end)
    |> List.to_tuple()
  end

  defp do_associative_scan([first | _] = elems, fun) do
    size = Nx.axis_size(first, 0)

    if size < 2 do
      elems
    else
      even = slice_elems(elems, 0, size - 1, 2)
      odd = slice_elems(elems, 1, size - 1, 2)

      reduced_pairs = fun.(even, odd)
      scanned_odd = do_associative_scan(reduced_pairs, fun)

      cond do
        size == 2 ->
          concatenate_elems([even, reduced_pairs])

        rem(size, 2) == 0 ->
          half = div(size, 2)

          scanned_even =
            fun.(slice_elems(scanned_odd, 0, half - 1, 1), slice_elems(even, 1, half - 1, 1))

          [slice_elems(even, 0, 1, 1), scanned_even]
          |> concatenate_elems()
          |> interleave_elems(scanned_odd)

        true ->
          scanned_even = fun.(scanned_odd, slice_elems(elems, 2, size - 2, 2))

          concatenate_elems([
            slice_elems(elems, 0, 1, 1),
            interleave_elems(scanned_odd, scanned_even)
          ])
      end
    end
  end

  defp slice_elems(elems, start, length, stride) do
    Enum.map(elems, &Nx.slice_along_axis(&1, start, length, axis: 0, strides: stride))
  end

  defp concatenate_elems(parts) do
    parts |> Enum.zip_with(& &1) |> Enum.map(&Nx.concatenate(&1, axis: 0))
  end

  defp interleave_elems(left, right) do
    Enum.zip_with(left, right, fn l, r ->
      shape = Nx.shape(l)

      [l, r]
      |> Nx.stack(axis: 1)
      |> Nx.reshape(put_elem(shape, 0, 2 * elem(shape, 0)))
    end)
  end

  defn normalize_tf(b, a) do
    num_coeffs = max(Nx.axis_size(b, 0), Nx.axis_size(a, 0))
    b = Nx.pad(b, 0, [{0, num_coeffs - Nx.axis_size(b, 0), 0}])
    a = Nx.pad(a, 0, [{0, num_coeffs - Nx.axis_size(a, 0), 0}])
    a0 = a[0]
    {Nx.divide(b, a0), Nx.divide(a, a0)}
  end

  # The observable canonical form, so the state is scipy's `zi`;
  # NxSignal.LTI.tf2ss returns the transpose.
  defn df2t_state_space(b, a) do
    k = Nx.axis_size(a, 0) - 1
    a_tail = a[1..-1//1]
    rows = Nx.iota({k, k}, axis: 0)
    cols = Nx.iota({k, k}, axis: 1)

    transition =
      Nx.select(cols == 0, Nx.new_axis(-a_tail, 1), 0) + Nx.select(cols == rows + 1, 1, 0)

    {transition, b[1..-1//1] - a_tail * b[0]}
  end

  defn df2t_filter(b, a, x, zi, opts \\ []) do
    opts = keyword!(opts, method: :scan)

    case opts[:method] do
      :scan -> df2t_scan(b, a, x, zi)
      :sequential -> df2t_sequential(b, a, x, zi)
    end
  end

  # The initial state is the first element, the constant map (0, zi), so
  # prefix m is the state before sample m.
  defnp df2t_scan(b, a, x, zi) do
    {transition, input_gain} = df2t_state_space(b, a)
    n = Nx.axis_size(x, 0)
    k = Nx.axis_size(zi, 0)

    transitions =
      Nx.concatenate([
        Nx.broadcast(Nx.tensor(0, type: Nx.type(transition)), {1, k, k}),
        Nx.broadcast(transition, {n, k, k})
      ])

    offsets = Nx.concatenate([Nx.new_axis(zi, 0), Nx.new_axis(x, 1) * input_gain])

    states = scan_affine(transitions, offsets)

    y = states[[0..(n - 1), 0]] + b[0] * x
    {y, states[n]}
  end

  defnp df2t_sequential(b, a, x, zi) do
    n = Nx.axis_size(x, 0)
    b_tail = b[1..-1//1]
    a_tail = a[1..-1//1]

    {_, y, state, _, _, _, _} =
      while {i = 0, y = x * 0, state = zi, b, b_tail, a_tail, x}, i < n do
        yi = b[0] * x[i] + state[0]
        state = Nx.pad(state, 0, [{-1, 1, 0}]) + b_tail * x[i] - a_tail * yi
        {i + 1, Nx.put_slice(y, [i], Nx.new_axis(yi, 0)), state, b, b_tail, a_tail, x}
      end

    {y, state}
  end

  deftransformp scan_affine(transitions, offsets) do
    {_, states} = associative_scan({transitions, offsets}, &affine_combine/2)
    states
  end

  # Applying (A1, b1) then (A2, b2) is (A2·A1, A2·b1 + b2), batched over axis 0.
  defp affine_combine({a1, b1}, {a2, b2}) do
    {Nx.dot(a2, [2], [0], a1, [1], [0]), Nx.add(Nx.dot(a2, [2], [0], b1, [1], [0]), b2)}
  end
end
