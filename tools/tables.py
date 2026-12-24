"""Writes csrc/math_tables.h: the tables of the math kernels, each number as
the double nearest to it and the rest. Plain Python, 60 digits."""
import struct
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 60
ONE = Decimal(1)


def atan(x):
    if x > Decimal("0.2"):  # halve the angle first
        return 2 * atan(x / (1 + (1 + x * x).sqrt()))
    total, power, n = Decimal(0), x, 1
    while abs(power) > Decimal(10) ** -58:
        total += power / n if n % 4 == 1 else -power / n
        power *= x * x
        n += 2
    return total


PI = 4 * atan(ONE)
LN2 = Decimal(2).ln()


def sin_cos(x):
    s, c, term, n = Decimal(0), Decimal(0), ONE, 0
    while abs(term) > Decimal(10) ** -58 or n < 4:
        if n % 2 == 0:
            c += term if n % 4 == 0 else -term
        else:
            s += term if n % 4 == 1 else -term
        n += 1
        term *= x / n
    return s, c


def split(x):
    high = float(x)
    return high, float(x - Decimal(high))


def cut(x, bits):
    """x with the lowest bits of its 53 left out, and two doubles for the rest."""
    import math

    m, e = math.frexp(float(x))
    high = math.ldexp(math.floor(m * 2**bits), e - bits)
    return (high, *split(x - Decimal(high)))


def row(numbers):
    return "    {" + ", ".join(float.hex(float(x)) for x in numbers) + "},"


def table(name, width, rows, about):
    return [f"// {about}", f"alignas(64) constexpr double {name}[{len(rows)}][{width}] = {{", *map(row, rows), "};", ""]


def constant(name, numbers, about):
    return [f"constexpr double {name}[] = {{" + ", ".join(float.hex(float(x)) for x in numbers) + f"}};  // {about}"]


lines = ["// Written by tools/tables.py.", "#pragma once", "", "namespace turbo {", ""]
lines += table("kExp", 2, [split((LN2 * j / 64).exp()) for j in range(64)], "2^(j / 64)")
# z is cut out of x so that it lies from OFFSET to twice that, in 128 parts by its
# bits. An inverse in 128ths leaves z / c - 1 exact in a double.
OFFSET = 0x3FE6A00000000000
rows = []
for j in range(128):
    start, end = (struct.unpack("d", struct.pack("Q", OFFSET + (k << 45)))[0] for k in (j, j + 1))
    start, end = Decimal(start), Decimal(end)
    inverse = ONE if start <= ONE <= end else Decimal(round(256 / (start + end))) / 128
    value = -inverse.ln()
    high = Decimal(int((value * 2**41).to_integral_value())) / 2**41
    rest = max(abs(start * inverse - 1), abs(end * inverse - 1))
    assert rest < Decimal("0.0118") and (inverse == 1 and rest <= ONE / 128 or abs(high) >= rest), (j, rest, high)
    rows.append((float(inverse), float(high), float(value - high), 0.0))
lines += table("kLog", 4, rows, "for the parts of z: 1 / z, about; -log of that in two parts")
rows = []
for j in range(128):
    s, c = sin_cos(PI * j / 128)
    rows.append((*split(s), *split(c)))
lines += table("kSin", 4, rows, "sin and cos of j pi / 128")
rows = []
for turn, sign in ((0, 1), (1, -1), (1, 1), (2, -1)):
    rows += [split(PI * turn / 2 + sign * atan(Decimal(j) / 64)) for j in range(65)]
lines += table("kAtan", 2, rows, "a = atan(j / 64), pi / 2 - a, pi / 2 + a, pi - a")
high = Decimal(int((LN2 * 2**42).to_integral_value())) / 2**42
lines += constant("kLn2", (high, *split(LN2 - high)), "ln 2: the first part times any exponent is exact")
lines += constant("kLn2Over64", split(LN2 / 64), "ln 2 / 64")
lines += constant("kPiOver128", cut(PI / 128, 33), "pi / 128: the first part times numbers below 2^20 is exact")
lines += [f"constexpr long long kLogOffset = {OFFSET:#x};  // the bits of the least z"]
lines += ["", "}  // namespace turbo", ""]
Path(__file__).parents[1].joinpath("csrc/math_tables.h").write_text("\n".join(lines), encoding="utf-8", newline="\n")
