// A 3-D launch: grid (2,3,2) x block (4,2,2), 192 GPU threads. Each thread
// returns 100 * (1000000 + 100000 tz + 10000 ty + 1000 tx + 100 bz + 10 by + bx)
// plus the value it reads from its own object, so every result line shows all
// six IDs of the thread the driver numbers k.
//
// The expected lines were written from the mapping alone, not from a run:
// thread k is team k / 16 and thread k % 16 within it; a team index T is
// bx = T % 2, by = (T / 2) % 3, bz = T / 6, and a thread index t is
// tx = t % 4, ty = (t / 4) % 2, tz = t / 8 (X fastest). The read value, from
// 0 to 16 with the default range, is the last two digits; replay must repeat
// every line exactly, with conflicting geometry options, so each thread reads
// its own recorded slice.
//
// RUN: %inputgen-gpu-build ids -O2 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=2,3,2 --num-threads=4,2,2 --inputgen-data=%t.record > %t.generate.out
// RUN: FileCheck %s --check-prefix=GEN < %t.generate.out
// RUN: %inputgen-gpu replay %t.generate --num-teams=1 --num-threads=1,1,1 --inputgen-data=%t.record > %t.replay.out
// RUN: sed -e '/^serialized input = /d' %t.generate.out > %t.generate.results
// RUN: sed -e 's/^replay //' %t.replay.out > %t.replay.results
// RUN: cmp %t.generate.results %t.replay.results
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GEN: serialized input = {{.*}}.record
// GEN:      {{^}}result[0] = 1000000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[1] = 1001000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[2] = 1002000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[3] = 1003000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[4] = 1010000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[5] = 1011000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[6] = 1012000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[7] = 1013000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[8] = 1100000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[9] = 1101000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[10] = 1102000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[11] = 1103000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[12] = 1110000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[13] = 1111000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[14] = 1112000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[15] = 1113000{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[16] = 1000001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[17] = 1001001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[18] = 1002001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[19] = 1003001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[20] = 1010001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[21] = 1011001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[22] = 1012001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[23] = 1013001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[24] = 1100001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[25] = 1101001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[26] = 1102001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[27] = 1103001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[28] = 1110001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[29] = 1111001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[30] = 1112001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[31] = 1113001{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[32] = 1000010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[33] = 1001010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[34] = 1002010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[35] = 1003010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[36] = 1010010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[37] = 1011010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[38] = 1012010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[39] = 1013010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[40] = 1100010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[41] = 1101010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[42] = 1102010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[43] = 1103010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[44] = 1110010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[45] = 1111010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[46] = 1112010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[47] = 1113010{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[48] = 1000011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[49] = 1001011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[50] = 1002011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[51] = 1003011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[52] = 1010011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[53] = 1011011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[54] = 1012011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[55] = 1013011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[56] = 1100011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[57] = 1101011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[58] = 1102011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[59] = 1103011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[60] = 1110011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[61] = 1111011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[62] = 1112011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[63] = 1113011{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[64] = 1000020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[65] = 1001020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[66] = 1002020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[67] = 1003020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[68] = 1010020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[69] = 1011020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[70] = 1012020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[71] = 1013020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[72] = 1100020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[73] = 1101020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[74] = 1102020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[75] = 1103020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[76] = 1110020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[77] = 1111020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[78] = 1112020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[79] = 1113020{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[80] = 1000021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[81] = 1001021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[82] = 1002021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[83] = 1003021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[84] = 1010021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[85] = 1011021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[86] = 1012021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[87] = 1013021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[88] = 1100021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[89] = 1101021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[90] = 1102021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[91] = 1103021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[92] = 1110021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[93] = 1111021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[94] = 1112021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[95] = 1113021{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[96] = 1000100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[97] = 1001100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[98] = 1002100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[99] = 1003100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[100] = 1010100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[101] = 1011100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[102] = 1012100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[103] = 1013100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[104] = 1100100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[105] = 1101100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[106] = 1102100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[107] = 1103100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[108] = 1110100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[109] = 1111100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[110] = 1112100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[111] = 1113100{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[112] = 1000101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[113] = 1001101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[114] = 1002101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[115] = 1003101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[116] = 1010101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[117] = 1011101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[118] = 1012101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[119] = 1013101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[120] = 1100101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[121] = 1101101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[122] = 1102101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[123] = 1103101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[124] = 1110101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[125] = 1111101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[126] = 1112101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[127] = 1113101{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[128] = 1000110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[129] = 1001110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[130] = 1002110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[131] = 1003110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[132] = 1010110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[133] = 1011110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[134] = 1012110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[135] = 1013110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[136] = 1100110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[137] = 1101110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[138] = 1102110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[139] = 1103110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[140] = 1110110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[141] = 1111110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[142] = 1112110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[143] = 1113110{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[144] = 1000111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[145] = 1001111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[146] = 1002111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[147] = 1003111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[148] = 1010111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[149] = 1011111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[150] = 1012111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[151] = 1013111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[152] = 1100111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[153] = 1101111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[154] = 1102111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[155] = 1103111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[156] = 1110111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[157] = 1111111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[158] = 1112111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[159] = 1113111{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[160] = 1000120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[161] = 1001120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[162] = 1002120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[163] = 1003120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[164] = 1010120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[165] = 1011120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[166] = 1012120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[167] = 1013120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[168] = 1100120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[169] = 1101120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[170] = 1102120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[171] = 1103120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[172] = 1110120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[173] = 1111120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[174] = 1112120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[175] = 1113120{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[176] = 1000121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[177] = 1001121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[178] = 1002121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[179] = 1003121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[180] = 1010121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[181] = 1011121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[182] = 1012121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[183] = 1013121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[184] = 1100121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[185] = 1101121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[186] = 1102121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[187] = 1103121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[188] = 1110121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[189] = 1111121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[190] = 1112121{{[0-9][0-9]$}}
// GEN-NEXT: {{^}}result[191] = 1113121{{[0-9][0-9]$}}
// GEN-NOT: result[192]

int ids(int *P) {
#if defined(__NVPTX__)
  int Bx = __nvvm_read_ptx_sreg_ctaid_x(), By = __nvvm_read_ptx_sreg_ctaid_y(),
      Bz = __nvvm_read_ptx_sreg_ctaid_z(), Tx = __nvvm_read_ptx_sreg_tid_x(),
      Ty = __nvvm_read_ptx_sreg_tid_y(), Tz = __nvvm_read_ptx_sreg_tid_z();
#else
  int Bx = __builtin_amdgcn_workgroup_id_x(),
      By = __builtin_amdgcn_workgroup_id_y(),
      Bz = __builtin_amdgcn_workgroup_id_z(),
      Tx = __builtin_amdgcn_workitem_id_x(),
      Ty = __builtin_amdgcn_workitem_id_y(),
      Tz = __builtin_amdgcn_workitem_id_z();
#endif
  int Ids =
      1000000 + 100000 * Tz + 10000 * Ty + 1000 * Tx + 100 * Bz + 10 * By + Bx;
  return 100 * Ids + P[0];
}
