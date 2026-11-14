// The digit a selector (row word, bit shift) picks out of that row word.
uint booleanity_digit(ulong value, uint2 selector, uint radix) {
    if (selector.x == 2) value &= 0x00FFFFFFFFFFFFFFul;
    if (selector.x == 3) {
        if (value == 0) return radix;
        value--;
    }
    return uint(value >> selector.y) & (radix - 1);
}
uint booleanity_index(ulong4 row, uint2 selector, uint radix) {
    return booleanity_digit(row[selector.x], selector, radix);
}
// Column `selector`'s digit of row `row` (the tail's past the prefix). Only
// the row word holding the digit is read: a thread handles one column at a
// time, and a row is four words.
uint booleanity_index(device const ulong4* rows, constant ulong4& tail, ulong row, uint prefix,
                      uint2 selector, uint radix) {
    return booleanity_digit(row < prefix ? rows[row][selector.x] : tail[selector.x], selector, radix);
}
