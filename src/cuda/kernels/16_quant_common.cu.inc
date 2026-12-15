// ── 16_quant_common ──
// ─────────────────────────────────────────────────────────────────────────────
// Квантованный экспертный gemv с деквантом в ядре (этап 1.6): строка
// эксперта читается из ПЛОТНОГО тензора по формату, без развёртывания
// всего эксперта в f32 (IQ3_S-файл: 128 экспертов × 3,77 МБ).
// fmt: 0 = f32, 1 = Q8_0 (34 Б/32), 2 = IQ4_NL (18 Б/32), 3 = IQ3_S (110 Б/256).
// Алгоритмы декванта — точный порт `weights_map::dequant_*` (сверка —
// тест на реальном файле: one-hot активация вытаскивает строку весов).
__device__ unsigned long long IQ3S_GRID[512] = {
    0x01010101ULL, 0x01010103ULL, 0x01010105ULL, 0x0101010bULL, 0x0101010fULL, 0x01010301ULL, 0x01010303ULL, 0x01010305ULL,
    0x01010309ULL, 0x0101030dULL, 0x01010501ULL, 0x01010503ULL, 0x0101050bULL, 0x01010707ULL, 0x01010901ULL, 0x01010905ULL,
    0x0101090bULL, 0x0101090fULL, 0x01010b03ULL, 0x01010b07ULL, 0x01010d01ULL, 0x01010d05ULL, 0x01010f03ULL, 0x01010f09ULL,
    0x01010f0fULL, 0x01030101ULL, 0x01030103ULL, 0x01030105ULL, 0x01030109ULL, 0x01030301ULL, 0x01030303ULL, 0x0103030bULL,
    0x01030501ULL, 0x01030507ULL, 0x0103050fULL, 0x01030703ULL, 0x0103070bULL, 0x01030909ULL, 0x01030d03ULL, 0x01030d0bULL,
    0x01030f05ULL, 0x01050101ULL, 0x01050103ULL, 0x0105010bULL, 0x0105010fULL, 0x01050301ULL, 0x01050307ULL, 0x0105030dULL,
    0x01050503ULL, 0x0105050bULL, 0x01050701ULL, 0x01050709ULL, 0x01050905ULL, 0x0105090bULL, 0x0105090fULL, 0x01050b03ULL,
    0x01050b07ULL, 0x01050f01ULL, 0x01050f07ULL, 0x01070107ULL, 0x01070303ULL, 0x0107030bULL, 0x01070501ULL, 0x01070505ULL,
    0x01070703ULL, 0x01070707ULL, 0x0107070dULL, 0x01070909ULL, 0x01070b01ULL, 0x01070b05ULL, 0x01070d0fULL, 0x01070f03ULL,
    0x01070f0bULL, 0x01090101ULL, 0x01090307ULL, 0x0109030fULL, 0x01090503ULL, 0x01090509ULL, 0x01090705ULL, 0x01090901ULL,
    0x01090907ULL, 0x01090b03ULL, 0x01090f01ULL, 0x010b0105ULL, 0x010b0109ULL, 0x010b0501ULL, 0x010b0505ULL, 0x010b050dULL,
    0x010b0707ULL, 0x010b0903ULL, 0x010b090bULL, 0x010b090fULL, 0x010b0d0dULL, 0x010b0f07ULL, 0x010d010dULL, 0x010d0303ULL,
    0x010d0307ULL, 0x010d0703ULL, 0x010d0b05ULL, 0x010d0f03ULL, 0x010f0101ULL, 0x010f0105ULL, 0x010f0109ULL, 0x010f0501ULL,
    0x010f0505ULL, 0x010f050dULL, 0x010f0707ULL, 0x010f0b01ULL, 0x010f0b09ULL, 0x03010101ULL, 0x03010103ULL, 0x03010105ULL,
    0x03010109ULL, 0x03010301ULL, 0x03010303ULL, 0x03010307ULL, 0x0301030bULL, 0x0301030fULL, 0x03010501ULL, 0x03010505ULL,
    0x03010703ULL, 0x03010709ULL, 0x0301070dULL, 0x03010b09ULL, 0x03010b0dULL, 0x03010d03ULL, 0x03010f05ULL, 0x03030101ULL,
    0x03030103ULL, 0x03030107ULL, 0x0303010dULL, 0x03030301ULL, 0x03030309ULL, 0x03030503ULL, 0x03030701ULL, 0x03030707ULL,
    0x03030903ULL, 0x03030b01ULL, 0x03030b05ULL, 0x03030f01ULL, 0x03030f0dULL, 0x03050101ULL, 0x03050305ULL, 0x0305030bULL,
    0x0305030fULL, 0x03050501ULL, 0x03050509ULL, 0x03050705ULL, 0x03050901ULL, 0x03050907ULL, 0x03050b0bULL, 0x03050d01ULL,
    0x03050f05ULL, 0x03070103ULL, 0x03070109ULL, 0x0307010fULL, 0x03070301ULL, 0x03070307ULL, 0x03070503ULL, 0x0307050fULL,
    0x03070701ULL, 0x03070709ULL, 0x03070903ULL, 0x03070d05ULL, 0x03070f01ULL, 0x03090107ULL, 0x0309010bULL, 0x03090305ULL,
    0x03090309ULL, 0x03090703ULL, 0x03090707ULL, 0x03090905ULL, 0x0309090dULL, 0x03090b01ULL, 0x03090b09ULL, 0x030b0103ULL,
    0x030b0301ULL, 0x030b0307ULL, 0x030b0503ULL, 0x030b0701ULL, 0x030b0705ULL, 0x030b0b03ULL, 0x030d0501ULL, 0x030d0509ULL,
    0x030d050fULL, 0x030d0909ULL, 0x030d090dULL, 0x030f0103ULL, 0x030f0107ULL, 0x030f0301ULL, 0x030f0305ULL, 0x030f0503ULL,
    0x030f070bULL, 0x030f0903ULL, 0x030f0d05ULL, 0x030f0f01ULL, 0x05010101ULL, 0x05010103ULL, 0x05010107ULL, 0x0501010bULL,
    0x0501010fULL, 0x05010301ULL, 0x05010305ULL, 0x05010309ULL, 0x0501030dULL, 0x05010503ULL, 0x05010507ULL, 0x0501050fULL,
    0x05010701ULL, 0x05010705ULL, 0x05010903ULL, 0x05010907ULL, 0x0501090bULL, 0x05010b01ULL, 0x05010b05ULL, 0x05010d0fULL,
    0x05010f01ULL, 0x05010f07ULL, 0x05010f0bULL, 0x05030101ULL, 0x05030105ULL, 0x05030301ULL, 0x05030307ULL, 0x0503030fULL,
    0x05030505ULL, 0x0503050bULL, 0x05030703ULL, 0x05030709ULL, 0x05030905ULL, 0x05030b03ULL, 0x05050103ULL, 0x05050109ULL,
    0x0505010fULL, 0x05050503ULL, 0x05050507ULL, 0x05050701ULL, 0x0505070fULL, 0x05050903ULL, 0x05050b07ULL, 0x05050b0fULL,
    0x05050f03ULL, 0x05050f09ULL, 0x05070101ULL, 0x05070105ULL, 0x0507010bULL, 0x05070303ULL, 0x05070505ULL, 0x05070509ULL,
    0x05070703ULL, 0x05070707ULL, 0x05070905ULL, 0x05070b01ULL, 0x05070d0dULL, 0x05090103ULL, 0x0509010fULL, 0x05090501ULL,
    0x05090507ULL, 0x05090705ULL, 0x0509070bULL, 0x05090903ULL, 0x05090f05ULL, 0x05090f0bULL, 0x050b0109ULL, 0x050b0303ULL,
    0x050b0505ULL, 0x050b070fULL, 0x050b0901ULL, 0x050b0b07ULL, 0x050b0f01ULL, 0x050d0101ULL, 0x050d0105ULL, 0x050d010fULL,
    0x050d0503ULL, 0x050d0b0bULL, 0x050d0d03ULL, 0x050f010bULL, 0x050f0303ULL, 0x050f050dULL, 0x050f0701ULL, 0x050f0907ULL,
    0x050f0b01ULL, 0x07010105ULL, 0x07010303ULL, 0x07010307ULL, 0x0701030bULL, 0x0701030fULL, 0x07010505ULL, 0x07010703ULL,
    0x07010707ULL, 0x0701070bULL, 0x07010905ULL, 0x07010909ULL, 0x0701090fULL, 0x07010b03ULL, 0x07010d07ULL, 0x07010f03ULL,
    0x07030103ULL, 0x07030107ULL, 0x0703010bULL, 0x07030309ULL, 0x07030503ULL, 0x07030507ULL, 0x07030901ULL, 0x07030d01ULL,
    0x07030f05ULL, 0x07030f0dULL, 0x07050101ULL, 0x07050305ULL, 0x07050501ULL, 0x07050705ULL, 0x07050709ULL, 0x07050b01ULL,
    0x07070103ULL, 0x07070301ULL, 0x07070309ULL, 0x07070503ULL, 0x07070507ULL, 0x0707050fULL, 0x07070701ULL, 0x07070903ULL,
    0x07070907ULL, 0x0707090fULL, 0x07070b0bULL, 0x07070f07ULL, 0x07090107ULL, 0x07090303ULL, 0x0709030dULL, 0x07090505ULL,
    0x07090703ULL, 0x07090b05ULL, 0x07090d01ULL, 0x07090d09ULL, 0x070b0103ULL, 0x070b0301ULL, 0x070b0305ULL, 0x070b050bULL,
    0x070b0705ULL, 0x070b0909ULL, 0x070b0b0dULL, 0x070b0f07ULL, 0x070d030dULL, 0x070d0903ULL, 0x070f0103ULL, 0x070f0107ULL,
    0x070f0501ULL, 0x070f0505ULL, 0x070f070bULL, 0x09010101ULL, 0x09010109ULL, 0x09010305ULL, 0x09010501ULL, 0x09010509ULL,
    0x0901050fULL, 0x09010705ULL, 0x09010903ULL, 0x09010b01ULL, 0x09010f01ULL, 0x09030105ULL, 0x0903010fULL, 0x09030303ULL,
    0x09030307ULL, 0x09030505ULL, 0x09030701ULL, 0x0903070bULL, 0x09030907ULL, 0x09030b03ULL, 0x09030b0bULL, 0x09050103ULL,
    0x09050107ULL, 0x09050301ULL, 0x0905030bULL, 0x09050503ULL, 0x09050707ULL, 0x09050901ULL, 0x09050b0fULL, 0x09050d05ULL,
    0x09050f01ULL, 0x09070109ULL, 0x09070303ULL, 0x09070307ULL, 0x09070501ULL, 0x09070505ULL, 0x09070703ULL, 0x0907070bULL,
    0x09090101ULL, 0x09090105ULL, 0x09090509ULL, 0x0909070fULL, 0x09090901ULL, 0x09090f03ULL, 0x090b010bULL, 0x090b010fULL,
    0x090b0503ULL, 0x090b0d05ULL, 0x090d0307ULL, 0x090d0709ULL, 0x090d0d01ULL, 0x090f0301ULL, 0x090f030bULL, 0x090f0701ULL,
    0x090f0907ULL, 0x090f0b03ULL, 0x0b010105ULL, 0x0b010301ULL, 0x0b010309ULL, 0x0b010505ULL, 0x0b010901ULL, 0x0b010909ULL,
    0x0b01090fULL, 0x0b010b05ULL, 0x0b010d0dULL, 0x0b010f09ULL, 0x0b030103ULL, 0x0b030107ULL, 0x0b03010bULL, 0x0b030305ULL,
    0x0b030503ULL, 0x0b030705ULL, 0x0b030f05ULL, 0x0b050101ULL, 0x0b050303ULL, 0x0b050507ULL, 0x0b050701ULL, 0x0b05070dULL,
    0x0b050b07ULL, 0x0b070105ULL, 0x0b07010fULL, 0x0b070301ULL, 0x0b07050fULL, 0x0b070909ULL, 0x0b070b03ULL, 0x0b070d0bULL,
    0x0b070f07ULL, 0x0b090103ULL, 0x0b090109ULL, 0x0b090501ULL, 0x0b090705ULL, 0x0b09090dULL, 0x0b0b0305ULL, 0x0b0b050dULL,
    0x0b0b0b03ULL, 0x0b0b0b07ULL, 0x0b0d0905ULL, 0x0b0f0105ULL, 0x0b0f0109ULL, 0x0b0f0505ULL, 0x0d010303ULL, 0x0d010307ULL,
    0x0d01030bULL, 0x0d010703ULL, 0x0d010707ULL, 0x0d010d01ULL, 0x0d030101ULL, 0x0d030501ULL, 0x0d03050fULL, 0x0d030d09ULL,
    0x0d050305ULL, 0x0d050709ULL, 0x0d050905ULL, 0x0d050b0bULL, 0x0d050d05ULL, 0x0d050f01ULL, 0x0d070101ULL, 0x0d070309ULL,
    0x0d070503ULL, 0x0d070901ULL, 0x0d09050bULL, 0x0d090907ULL, 0x0d090d05ULL, 0x0d0b0101ULL, 0x0d0b0107ULL, 0x0d0b0709ULL,
    0x0d0b0d01ULL, 0x0d0d010bULL, 0x0d0d0901ULL, 0x0d0f0303ULL, 0x0d0f0307ULL, 0x0f010101ULL, 0x0f010109ULL, 0x0f01010fULL,
    0x0f010501ULL, 0x0f010505ULL, 0x0f01070dULL, 0x0f010901ULL, 0x0f010b09ULL, 0x0f010d05ULL, 0x0f030105ULL, 0x0f030303ULL,
    0x0f030509ULL, 0x0f030907ULL, 0x0f03090bULL, 0x0f050103ULL, 0x0f050109ULL, 0x0f050301ULL, 0x0f05030dULL, 0x0f050503ULL,
    0x0f050701ULL, 0x0f050b03ULL, 0x0f070105ULL, 0x0f070705ULL, 0x0f07070bULL, 0x0f070b07ULL, 0x0f090103ULL, 0x0f09010bULL,
    0x0f090307ULL, 0x0f090501ULL, 0x0f090b01ULL, 0x0f0b0505ULL, 0x0f0b0905ULL, 0x0f0d0105ULL, 0x0f0d0703ULL, 0x0f0f0101ULL,
};

// KVALUES для IQ4_NL (iq4_nl): 16 значений, целочисленные «единицы».
// ВАЖНО: таблица ФАЙЛОВАЯ, а не локальный массив внутри функции — локальный
// массив с индексом, известным только в рантайме, компилятор кладёт в local
// memory (по сути в глобальную), и это давало 7× замедление декванта IQ4_NL
// (down-проекция экспертов: 3,0 мс против 0,4 мс в изоляции).
__device__ const float IQ4NL_KV[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f,
                                       -22.f,   -10.f,  1.f,   13.f,  25.f,  38.f,
                                       53.f,    69.f,   89.f,  113.f};

__device__ __forceinline__ float iq4nl_val(int q) {
    return IQ4NL_KV[q & 0xF];
}

__device__ __forceinline__ float h2f(const unsigned char* b) {
    unsigned short h = (unsigned short)(b[0] | (b[1] << 8));
    unsigned int sign = (h >> 15) & 1u;
    unsigned int expo = (h >> 10) & 0x1fu;
    unsigned int mant = h & 0x3ffu;
    float v;
    if (expo == 0) {
        v = ldexpf((float)mant, -24);
    } else if (expo == 31) {
        v = mant ? NAN : INFINITY;
    } else {
        v = ldexpf((float)(mant | 0x400), (int)expo - 25);
    }
    return sign ? -v : v;
}

// IQ3_XXS: та же таблица, что IQ3XXS_GRID в weights_map.rs (256 × u64),
// и маски знаков KSIGNS_IQ2XS (128 × u8). Сгенерировано из Rust-источника;
// паритет проверяет тест kv_tables_match_host (парсит этот файл).

__device__ unsigned long long IQ3XXS_GRID_DEV[256] = {
    0x04040404ULL, 0x04040414ULL, 0x04040424ULL, 0x04040c0cULL, 0x04040c1cULL, 0x04040c3eULL, 0x04041404ULL, 0x04041414ULL,
    0x04041c0cULL, 0x04042414ULL, 0x04043e1cULL, 0x04043e2cULL, 0x040c040cULL, 0x040c041cULL, 0x040c0c04ULL, 0x040c0c14ULL,
    0x040c140cULL, 0x040c142cULL, 0x040c1c04ULL, 0x040c1c14ULL, 0x040c240cULL, 0x040c2c24ULL, 0x040c3e04ULL, 0x04140404ULL,
    0x04140414ULL, 0x04140424ULL, 0x04140c0cULL, 0x04141404ULL, 0x04141414ULL, 0x04141c0cULL, 0x04141c1cULL, 0x04141c3eULL,
    0x04142c0cULL, 0x04142c3eULL, 0x04143e2cULL, 0x041c040cULL, 0x041c043eULL, 0x041c0c04ULL, 0x041c0c14ULL, 0x041c142cULL,
    0x041c3e04ULL, 0x04240c1cULL, 0x04241c3eULL, 0x04242424ULL, 0x04242c3eULL, 0x04243e1cULL, 0x04243e2cULL, 0x042c040cULL,
    0x042c043eULL, 0x042c1c14ULL, 0x042c2c14ULL, 0x04341c2cULL, 0x04343424ULL, 0x043e0c04ULL, 0x043e0c24ULL, 0x043e0c34ULL,
    0x043e241cULL, 0x043e340cULL, 0x0c04040cULL, 0x0c04041cULL, 0x0c040c04ULL, 0x0c040c14ULL, 0x0c04140cULL, 0x0c04141cULL,
    0x0c041c04ULL, 0x0c041c14ULL, 0x0c041c24ULL, 0x0c04243eULL, 0x0c042c04ULL, 0x0c0c0404ULL, 0x0c0c0414ULL, 0x0c0c0c0cULL,
    0x0c0c1404ULL, 0x0c0c1414ULL, 0x0c14040cULL, 0x0c14041cULL, 0x0c140c04ULL, 0x0c140c14ULL, 0x0c14140cULL, 0x0c141c04ULL,
    0x0c143e14ULL, 0x0c1c0404ULL, 0x0c1c0414ULL, 0x0c1c1404ULL, 0x0c1c1c0cULL, 0x0c1c2434ULL, 0x0c1c3434ULL, 0x0c24040cULL,
    0x0c24042cULL, 0x0c242c04ULL, 0x0c2c1404ULL, 0x0c2c1424ULL, 0x0c2c2434ULL, 0x0c2c3e0cULL, 0x0c34042cULL, 0x0c3e1414ULL,
    0x0c3e2404ULL, 0x14040404ULL, 0x14040414ULL, 0x14040c0cULL, 0x14040c1cULL, 0x14041404ULL, 0x14041414ULL, 0x14041434ULL,
    0x14041c0cULL, 0x14042414ULL, 0x140c040cULL, 0x140c041cULL, 0x140c042cULL, 0x140c0c04ULL, 0x140c0c14ULL, 0x140c140cULL,
    0x140c1c04ULL, 0x140c341cULL, 0x140c343eULL, 0x140c3e04ULL, 0x14140404ULL, 0x14140414ULL, 0x14140c0cULL, 0x14140c3eULL,
    0x14141404ULL, 0x14141414ULL, 0x14141c3eULL, 0x14142404ULL, 0x14142c2cULL, 0x141c040cULL, 0x141c0c04ULL, 0x141c0c24ULL,
    0x141c3e04ULL, 0x141c3e24ULL, 0x14241c2cULL, 0x14242c1cULL, 0x142c041cULL, 0x142c143eULL, 0x142c240cULL, 0x142c3e24ULL,
    0x143e040cULL, 0x143e041cULL, 0x143e0c34ULL, 0x143e242cULL, 0x1c04040cULL, 0x1c040c04ULL, 0x1c040c14ULL, 0x1c04140cULL,
    0x1c04141cULL, 0x1c042c04ULL, 0x1c04342cULL, 0x1c043e14ULL, 0x1c0c0404ULL, 0x1c0c0414ULL, 0x1c0c1404ULL, 0x1c0c1c0cULL,
    0x1c0c2424ULL, 0x1c0c2434ULL, 0x1c14040cULL, 0x1c14041cULL, 0x1c140c04ULL, 0x1c14142cULL, 0x1c142c14ULL, 0x1c143e14ULL,
    0x1c1c0c0cULL, 0x1c1c1c1cULL, 0x1c241c04ULL, 0x1c24243eULL, 0x1c243e14ULL, 0x1c2c0404ULL, 0x1c2c0434ULL, 0x1c2c1414ULL,
    0x1c2c2c2cULL, 0x1c340c24ULL, 0x1c341c34ULL, 0x1c34341cULL, 0x1c3e1c1cULL, 0x1c3e3404ULL, 0x24040424ULL, 0x24040c3eULL,
    0x24041c2cULL, 0x24041c3eULL, 0x24042c1cULL, 0x24042c3eULL, 0x240c3e24ULL, 0x24141404ULL, 0x24141c3eULL, 0x24142404ULL,
    0x24143404ULL, 0x24143434ULL, 0x241c043eULL, 0x241c242cULL, 0x24240424ULL, 0x24242c0cULL, 0x24243424ULL, 0x242c142cULL,
    0x242c241cULL, 0x242c3e04ULL, 0x243e042cULL, 0x243e0c04ULL, 0x243e0c14ULL, 0x243e1c04ULL, 0x2c040c14ULL, 0x2c04240cULL,
    0x2c043e04ULL, 0x2c0c0404ULL, 0x2c0c0434ULL, 0x2c0c1434ULL, 0x2c0c2c2cULL, 0x2c140c24ULL, 0x2c141c14ULL, 0x2c143e14ULL,
    0x2c1c0414ULL, 0x2c1c2c1cULL, 0x2c240c04ULL, 0x2c24141cULL, 0x2c24143eULL, 0x2c243e14ULL, 0x2c2c0414ULL, 0x2c2c1c0cULL,
    0x2c342c04ULL, 0x2c3e1424ULL, 0x2c3e2414ULL, 0x34041424ULL, 0x34042424ULL, 0x34042434ULL, 0x34043424ULL, 0x340c140cULL,
    0x340c340cULL, 0x34140c3eULL, 0x34143424ULL, 0x341c1c04ULL, 0x341c1c34ULL, 0x34242424ULL, 0x342c042cULL, 0x342c2c14ULL,
    0x34341c1cULL, 0x343e041cULL, 0x343e140cULL, 0x3e04041cULL, 0x3e04042cULL, 0x3e04043eULL, 0x3e040c04ULL, 0x3e041c14ULL,
    0x3e042c14ULL, 0x3e0c1434ULL, 0x3e0c2404ULL, 0x3e140c14ULL, 0x3e14242cULL, 0x3e142c14ULL, 0x3e1c0404ULL, 0x3e1c0c2cULL,
    0x3e1c1c1cULL, 0x3e1c3404ULL, 0x3e24140cULL, 0x3e24240cULL, 0x3e2c0404ULL, 0x3e2c0414ULL, 0x3e2c1424ULL, 0x3e341c04ULL,
};
__device__ unsigned char IQ3XXS_SIGNS_DEV[128] = {
    0u, 129u, 130u, 3u, 132u, 5u, 6u, 135u, 136u, 9u, 10u, 139u, 12u, 141u, 142u, 15u,
    144u, 17u, 18u, 147u, 20u, 149u, 150u, 23u, 24u, 153u, 154u, 27u, 156u, 29u, 30u, 159u,
    160u, 33u, 34u, 163u, 36u, 165u, 166u, 39u, 40u, 169u, 170u, 43u, 172u, 45u, 46u, 175u,
    48u, 177u, 178u, 51u, 180u, 53u, 54u, 183u, 184u, 57u, 58u, 187u, 60u, 189u, 190u, 63u,
    192u, 65u, 66u, 195u, 68u, 197u, 198u, 71u, 72u, 201u, 202u, 75u, 204u, 77u, 78u, 207u,
    80u, 209u, 210u, 83u, 212u, 85u, 86u, 215u, 216u, 89u, 90u, 219u, 92u, 221u, 222u, 95u,
    96u, 225u, 226u, 99u, 228u, 101u, 102u, 231u, 232u, 105u, 106u, 235u, 108u, 237u, 238u, 111u,
    240u, 113u, 114u, 243u, 116u, 245u, 246u, 119u, 120u, 249u, 250u, 123u, 252u, 125u, 126u, 255u,
};

// ── квантованные элементы 3- и 4-битных форматов GGML ────────────────────
// Контракт: (указатель на начало БЛОКА, индекс элемента внутри блока).
// Раскладки сверены с хостовым dequant_* в weights_map.rs (тесты
// cuda_dequant_matches_host), у IQ3_XXS — ещё и gguf-py.

// Q4_0 канонический ggml (18 Б/32): d(f16)@0, qs[16]@2; байт j — элементы
// j (мл. ниббл) и j+16 (ст. ниббл); значение (q−8)·d.
__device__ __forceinline__ float q4_0_el(const unsigned char* blk, int j) {
    const float d = h2f(blk);
    const int q = (j < 16) ? (blk[2 + j] & 0xF) : (blk[2 + (j - 16)] >> 4);
    return (float)(q - 8) * d;
}

// Q4_1 (20 Б/32): d@0, m@2, qs[16]@4; значение q·d + m.
__device__ __forceinline__ float q4_1_el(const unsigned char* blk, int j) {
    const float d = h2f(blk);
    const float m = h2f(blk + 2);
    const int q = (j < 16) ? (blk[4 + j] & 0xF) : (blk[4 + (j - 16)] >> 4);
    return (float)q * d + m;
}

// Q5_0 (22 Б/32): d(f16)@0, qh(u32 LE)@2, qs[16]@6; элемент j — младший
// ниббл байта j + 5-й бит j, элемент j+16 — старший ниббл + бит j+16;
// значение (q−16)·d.
__device__ __forceinline__ float q5_0_el(const unsigned char* blk, int j) {
    const float d = h2f(blk);
    const unsigned int qh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8)
        | ((unsigned int)blk[4] << 16) | ((unsigned int)blk[5] << 24);
    const int lo = j & 15;
    const unsigned int nib = (j < 16) ? (unsigned int)(blk[6 + lo] & 0xF)
                                     : (unsigned int)(blk[6 + lo] >> 4);
    // бит 5-го разряда: элемент j — бит j, элемент j+16 — бит j+16 (== индекс)
    const unsigned int bit = (qh >> j) & 1u;
    return ((float)(nib | (bit << 4)) - 16.0f) * d;
}

// Q5_1 (24 Б/32): d@0, m@2, qh(u32)@4, qs[16]@8; значение q·d + m.
__device__ __forceinline__ float q5_1_el(const unsigned char* blk, int j) {
    const float d = h2f(blk);
    const float m = h2f(blk + 2);
    const unsigned int qh = (unsigned int)blk[4] | ((unsigned int)blk[5] << 8)
        | ((unsigned int)blk[6] << 16) | ((unsigned int)blk[7] << 24);
    const int lo = j & 15;
    const unsigned int nib = (j < 16) ? (unsigned int)(blk[8 + lo] & 0xF)
                                     : (unsigned int)(blk[8 + lo] >> 4);
    const unsigned int bit = (qh >> j) & 1u;
    return (float)(nib | (bit << 4)) * d + m;
}

// E8M0-скейл (MXFP4) → f32, как ggml_e8m0_to_fp32_half.
__device__ __forceinline__ float e8m0_f32(unsigned char e) {
    const unsigned int bits = (e < 2) ? (0x00200000u << e) : (((unsigned int)e - 1u) << 23);
    return __uint_as_float(bits);
}

// kvalues_fp4 — «удвоенный» E2M1 (0,1,2,3,4,6,8,12 с обоими знаками).
__device__ __forceinline__ float fp4_val(int q) {
    const float kv[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
                          0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    return kv[q & 0xF];
}

// MXFP4 (17 Б/32): E8M0 @0, qs[16] @1; байт j — элементы j и j+16.
__device__ __forceinline__ float mxfp4_el(const unsigned char* blk, int j) {
    const float d = e8m0_f32(blk[0]);
    const int q = (j < 16) ? (blk[1 + j] & 0xF) : (blk[1 + (j - 16)] >> 4);
    return d * fp4_val(q);
}

// UE4M3-скейл (NVFP4): 4 бита экспоненты (bias 7), 3 мантиссы; 0 и 0x7F —
// ноль; результат ×0.5 (компенсация «удвоенных» kvalues_fp4).
__device__ __forceinline__ float ue4m3_f32(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (int)((x >> 3) & 0xF);
    const float man = (float)(x & 0x7);
    const float raw = (e == 0) ? man * ldexpf(1.0f, -9)
                               : (1.0f + man / 8.0f) * ldexpf(1.0f, e - 7);
    return raw * 0.5f;
}

// NVFP4 (36 Б/64): d[4] (UE4M3, по 16 весов) @0, qs[32] @4; байт qs[s*8+j] —
// элементы s*16+j (мл.) и s*16+j+8 (ст.).
__device__ __forceinline__ float nvfp4_el(const unsigned char* blk, int j) {
    const int s = j >> 4;
    const int r = j & 15;
    const float d = ue4m3_f32(blk[s]);
    const unsigned char q = blk[4 + s * 8 + (r & 7)];
    const int nib = (r < 8) ? (q & 0xF) : (q >> 4);
    return d * fp4_val(nib);
}

// IQ4_XS (136 Б/256): d(f16)@0, scales_h u16@2, scales_l[4]@4, qs[128]@8;
// 8 под-блоков по 32, шкала 6 бит = (scales_l-ниббл | scales_h·2 бита) − 32;
// ниббл — индекс в kvalues_iq4nl.
__device__ __forceinline__ float iq4xs_el(const unsigned char* sb, int j) {
    const int ib = j >> 5;
    const int r = j & 31;
    const float d = h2f(sb);
    const unsigned int sh = (unsigned int)sb[2] | ((unsigned int)sb[3] << 8);
    const unsigned int lown = ((unsigned int)sb[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu;
    const int ls = (int)(lown | (((sh >> (2 * ib)) & 3u) << 4));
    const float dl = d * (float)(ls - 32);
    const unsigned char q = sb[8 + ib * 16 + (r & 15)];
    const int nib = (r < 16) ? (q & 0xF) : (q >> 4);
    return dl * iq4nl_val(nib);
}


// IQ3_XXS (98 Б/256): d(f16)@0, qs[64]@2, ss[32]@66 (aux u32 на 32-элементный
// подблок: 4 × 7 бит масок знаков + 4 бита шкалы). Порядок эталона внутри
// подблока: 4 значения grid1, затем 4 значения grid2.
__device__ __forceinline__ float iq3xxs_el(const unsigned char* blk, int j) {
    const int ib = j >> 5;
    const int r = j & 31;
    const int l = r >> 3;
    const int pos = r & 7;
    const int a = 66 + 4 * ib;
    const unsigned int aux = (unsigned int)blk[a] | ((unsigned int)blk[a + 1] << 8)
        | ((unsigned int)blk[a + 2] << 16) | ((unsigned int)blk[a + 3] << 24);
    const float d = h2f(blk);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned char signs = IQ3XXS_SIGNS_DEV[(aux >> (7 * l)) & 127u];
    const int gidx = (pos < 4) ? blk[2 + 8 * ib + 2 * l] : blk[2 + 8 * ib + 2 * l + 1];
    const unsigned long long g = IQ3XXS_GRID_DEV[gidx];
    const int jj = (pos < 4) ? pos : pos - 4;
    const float b = (float)((g >> (8 * jj)) & 0xFFULL);
    const int sbit = (pos < 4) ? jj : jj + 4;
    const float sgn = (signs & (1u << sbit)) ? -1.0f : 1.0f;
    return db * b * sgn;
}

// Один элемент строки весов (row, i) в распакованном виде.
__device__ __forceinline__ float deq_elem(const unsigned char* row, int i, int fmt) {
    if (fmt == 0) {
        return ((const float*)row)[i];
    }
    if (fmt == 1) {
        // Q8_0: 34 Б на 32: d(f16) + 32×int8
        const unsigned char* blk = row + (i / 32) * 34;
        const float d = h2f(blk);
        return d * (float)((const signed char*)blk)[2 + (i % 32)];
    }
    if (fmt == 2) {
        // IQ4_NL: 18 Б на 32: d(f16) + 16 байт (два полубайта)
        const unsigned char* blk = row + (i / 32) * 18;
        const float d = h2f(blk);
        const int j = i % 32;
        const unsigned char q = blk[2 + (j & 15)];
        return d * iq4nl_val((j < 16) ? (q & 0xF) : (q >> 4));
    }
    // 4-битные: Q4_0(4), Q4_1(5), Q4_K(6), IQ4_XS(10), MXFP4(11), NVFP4(12)
    if (fmt == 4) {
        return q4_0_el(row + (i / 32) * 18, i % 32);
    }
    if (fmt == 5) {
        return q4_1_el(row + (i / 32) * 20, i % 32);
    }
    if (fmt == 6) {
        return q4kc_weight(row + (i / 256) * 144, i % 256);
    }
    if (fmt == 10) {
        return iq4xs_el(row + (i / 256) * 136, i % 256);
    }
    if (fmt == 11) {
        return mxfp4_el(row + (i / 32) * 17, i % 32);
    }
    if (fmt == 12) {
        return nvfp4_el(row + (i / 64) * 36, i % 64);
    }
    // 5/6-битные: Q5_K(7), Q6_K(8) — нужны для Q4_K_M-файлов
    if (fmt == 7) {
        return q5k_weight(row + (i / 256) * 176, i % 256);
    }
    if (fmt == 8) {
        return q6k_weight(row + (i / 256) * 210, i % 256);
    }
    // неквантованные эксперты: f16(16), bf16(17) — байты как есть
    if (fmt == 16) {
        return h2f(row + 2 * i);
    }
    if (fmt == 17) {
        const unsigned int bits = ((unsigned int)row[2 * i + 1] << 24)
            | ((unsigned int)row[2 * i] << 16);
        return __uint_as_float(bits);
    }
    // 5-битные классические: Q5_0(14), Q5_1(15)
    if (fmt == 14) {
        return q5_0_el(row + (i / 32) * 22, i % 32);
    }
    if (fmt == 15) {
        return q5_1_el(row + (i / 32) * 24, i % 32);
    }
    // 3-битные: Q3_K(9), IQ3_XXS(13), IQ3_S(3 — ниже)
    if (fmt == 9) {
        return q3k_weight(row + (i / 256) * 110, i % 256);
    }
    if (fmt == 13) {
        return iq3xxs_el(row + (i / 256) * 98, i % 256);
    }
    // IQ3_S (код 3): 110 Б на 256
    if (fmt != 3) {
        // неизвестный код: не декодируем молча как IQ3_S (прежнее поведение
        // fall-through давало тихо неверные числа при опечатке в коде)
        return 0.0f;
    }
    const unsigned char* blk = row + (i / 256) * 110;
    const float d = h2f(blk);
    const unsigned char* qs = blk + 2;
    const unsigned char* qh = blk + 66;
    const unsigned char* signs = blk + 74;
    const unsigned char* scales = blk + 106;
    // раскладка как в ggml dequantize_row_iq3_s: 4 группы по 64, в каждой
    // две половины по 32 (своя шкала и свой байт qh), половина — 4 пары по 8
    const int p = i % 256;
    const int g64 = p / 64;
    const int r = p % 64;
    const int half = r / 32;
    const int off = r % 32;
    const int l = off / 8;
    const int jj = off % 8;
    const unsigned int hqv = (unsigned int)qh[2 * g64 + half];
    const int sc = (half == 0) ? (scales[g64] & 0xF) : (scales[g64] >> 4);
    const float db = d * (1.0f + 2.0f * (float)sc);
    const int qbyte = g64 * 16 + half * 8 + ((jj < 4) ? 2 * l : 2 * l + 1);
    unsigned int gidx;
    int gb;
    if (jj < 4) {
        gidx = (unsigned int)qs[qbyte] | ((hqv << (8 - 2 * l)) & 256u);
        gb = jj;
    } else {
        gidx = (unsigned int)qs[qbyte] | ((hqv << (7 - 2 * l)) & 256u);
        gb = jj - 4;
    }
    const float g = (float)((IQ3S_GRID[gidx] >> (8 * gb)) & 0xFFULL);
    const float sgn = (signs[g64 * 8 + half * 4 + l] & (1u << jj)) ? -1.0f : 1.0f;
    return db * g * sgn;
}


// Блочная редукция суммы по k: warp-shuffle + shared для варпов; результат
// валиден в потоке 0. Нужна ядрам «блок на строку весов».
__device__ __forceinline__ float block_reduce_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// 8 значений одной ГРУППЫ блока IQ3_S: элементы группы (g64, half, l, jj=0..7)
// идут подряд, поэтому d, шкала, байт qh, байт знаков и два байта qs читаются
// ОДИН раз на 8 весов. Это снимает ~15 инструкций на вес из 20, которые платил
// поэлементный deq_elem (ncu: SM 87% при DRAM 2,7% — ядро инструкционное).
// g — номер группы внутри блока (0..31), blk — начало блока (110 Б).
__device__ __forceinline__ void iq3s_group8(const unsigned char* blk, int g, float d8[8]) {
    // p0 = g*8: g64 = p0/64 = g/8, half = (p0%64)/32 = (g%8)/4, l = (p0%32)/8 = g%4
    const int g64 = g >> 3;
    const int half = (g >> 2) & 1;
    const int l = g & 3;
    const unsigned int hqv = (unsigned int)blk[66 + 2 * g64 + half];
    const int qb = (g64 << 4) + (half << 3) + (l << 1);
    const unsigned int g1 = (unsigned int)blk[2 + qb] | ((hqv << (8 - 2 * l)) & 256u);
    const unsigned int g2 = (unsigned int)blk[2 + qb + 1] | ((hqv << (7 - 2 * l)) & 256u);
    const unsigned int sc = (half == 0) ? (unsigned int)(blk[106 + g64] & 0xF)
                                        : (unsigned int)(blk[106 + g64] >> 4);
    const float d = h2f(blk) * (1.0f + 2.0f * (float)sc);
    const unsigned char sgn = blk[74 + (g64 << 3) + (half << 2) + l];
    const unsigned long long v1 = IQ3S_GRID[g1];
    const unsigned long long v2 = IQ3S_GRID[g2];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x1 = (float)((v1 >> (8 * j)) & 0xFFULL);
        const float x2 = (float)((v2 >> (8 * j)) & 0xFFULL);
        d8[j] = d * x1 * ((sgn & (1u << j)) ? -1.0f : 1.0f);
        d8[j + 4] = d * x2 * ((sgn & (1u << (j + 4))) ? -1.0f : 1.0f);
    }
}

// 8 значений одной группы блока IQ4_NL (18 Б/32): элементы группы идут подряд,
// поэтому d и раскладка нибблов считаются один раз на 8 весов.
// g — номер группы внутри блока (0..3), blk — начало блока.
__device__ __forceinline__ void iq4nl_group8(const unsigned char* blk, int g, float d8[8]) {
    const float d = h2f(blk);
    const int r = g << 3;                       // 0,8,16,24
    const int off = (r < 16) ? r : r - 16;      // байт внутри 16
    const int shift = (r < 16) ? 0 : 4;         // мл. или ст. ниббл
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned int nib = ((unsigned int)blk[2 + off + j] >> shift) & 0xFu;
        d8[j] = d * iq4nl_val((int)nib);
    }
}

// c[r, col] = Σ_i a[r, i] · deq(w + col·row_bytes, i, fmt); w — [n][k] packed,
// строка = row_bytes байт. Поток на выходной элемент, аккумулятор в регистре.
// Универсальный путь для 3/4-битных весов, у которых нет специализированного
// ядра (Q4_0/Q4_1/Q4_K/Q5_K/Q6_K/Q3_K/IQ4_XS/MXFP4/NVFP4/IQ3_XXS).
extern "C" __global__ void gemm_rows_q_f32(
    const float* __restrict__ a,
    const unsigned char* __restrict__ w,
    float* __restrict__ c,
    int m, int k, int n, int fmt, int row_bytes)
{
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    const unsigned char* wrow = w + (size_t)col * (size_t)row_bytes;
    const float* arow = a + (size_t)row * (size_t)k;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) acc += arow[i] * deq_elem(wrow, i, fmt);
    __shared__ float sh[32];
    acc = block_reduce_sum(acc, sh);
    if (threadIdx.x == 0) c[(size_t)row * (size_t)n + col] = acc;
}

// Gather строк КВАНТОВАННОЙ таблицы эмбеддингов: y[r, j] = deq(row idx[r], j).
// Таблица держится row-major (from_quantized_rowmajor), fmt — код deq_elem.
// Поток на выходной элемент: строки таблицы читаются как есть, без перекладки
// суперблоков (та же геометрия, что у gemm_rows_q).
extern "C" __global__ void embedding_q_f32(
    const unsigned int* __restrict__ idx,
    const unsigned char* __restrict__ table,
    float* __restrict__ y,
    int rows_out, int d, int fmt, int row_bytes)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows_out * d) return;
    int r = i / d;
    int j = i - r * d;
    const unsigned char* row = table + (size_t)idx[r] * (size_t)row_bytes;
    y[i] = deq_elem(row, j, fmt);
}

// ── ModelOpt NVFP4 (nvfp4_rg16): декод-GEMV ────────────────────────────────
// Раскладка строки: [k/2 байт E2M1 (мл. ниббл — чётный элемент)][k/16 байт
// скейлов E4M3]; значение = e2m1 · e4m3 · global_scale. Блок на выходную
// строку, потоки — по 16-элементным блокам: 8 Б весов + 1 Б скейла на блок.

// E2M1 (FP4): 1 знак, 2 экспоненты (bias 1), 1 мантисса. Декод — арифметикой,
// без таблицы: LUT-загрузка (даже в одну строку L1) делает ядро LSU-bound
// (~1.4 загрузки на вес), а это на 5090 упирается в ~0.5–0.7 ТБ/с; 7 ALU-
// инструкций на вес дешевле (замер 11.12).
__device__ __forceinline__ float e2m1_to_f32(unsigned int n) {
    const unsigned int exp = (n >> 1) & 3u;
    const float man = (float)(n & 1u);
    const float v = (exp == 0) ? man * 0.5f
                               : (1.0f + man * 0.5f) * (float)(1u << (exp - 1));
    return (n & 8u) ? -v : v;
}

// Пара весов из байта (мл. ниббл — чётный элемент) · пара значений x.
__device__ __forceinline__ float e2m1_pair(unsigned int byte, float v0, float v1) {
    return e2m1_to_f32(byte & 0xF) * v0 + e2m1_to_f32(byte >> 4) * v1;
}

// 8 весов из одного 32-битного слова (4 байта × 2 ниббла) · 8 значений x.
// float4 передаются ПО ЗНАЧЕНИЮ: адрес локального float4 вынудил бы спил
// в local-память.
__device__ __forceinline__ float dot8_e2m1(unsigned int word, const float4 a,
                                           const float4 b) {
    return e2m1_pair((word      ) & 0xFFu, a.x, a.y)
         + e2m1_pair((word >>  8) & 0xFFu, a.z, a.w)
         + e2m1_pair((word >> 16) & 0xFFu, b.x, b.y)
         + e2m1_pair((word >> 24) & 0xFFu, b.z, b.w);
}

// FP8 E4M3 (FN) → f32: 1 знак, 4 экспоненты (bias 7), 3 мантиссы; 0x7F/0xFF —
// NaN (у FN нет бесконечности; максимум 0x7E = 448, а exp=15 при m<7 — это
// 256…448, а НЕ насыщение). Субнормаль: m·2^-9.
__device__ __forceinline__ float fp8_e4m3_to_f32(unsigned int b) {
    const int exp = (int)((b >> 3) & 0xFu);
    const float man = (float)(b & 0x7u);
    if (exp == 15 && man == 7.0f) return __int_as_float(0x7fc00000);
    const float v = (exp == 0) ? man * 0.001953125f
                               : (1.0f + man * 0.125f) * exp2f((float)(exp - 7));
    return (b & 0x80u) ? -v : v;
}

// 16 E2M1-нибблов (8 байт, мл. ниббл — чётный вес) → 16 f32 × scale через
// аппаратную конверсию fp4x2→half2 (cvt.rn.f16x2.e2m1x2 на Blackwell):
// дешевле софтового e2m1_to_f32 на каждый ниббл в instruction-bound GEMV.
__device__ __forceinline__ void e2m1x16_to_f32_scaled(
    unsigned long long w8, float sc, float wf[16])
{
    const unsigned char* by = reinterpret_cast<const unsigned char*>(&w8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __half2 h2 =
            __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)by[i], __NV_E2M1);
        const float2 f = __half22float2(h2);
        wf[2 * i] = f.x * sc;
        wf[2 * i + 1] = f.y * sc;
    }
}

// Декод-GEMV: y[row] = gs · Σ_i e2m1(w) · e4m3(s) · x[i].
// ОДИН ВАРП НА СТРОКУ: лейн берёт блоки 16 весов с шагом 32 (соседние лейны
// читают соседние 8-байтные блоки — варп-загрузка 256 Б подряд), в конце —
// warp-shuffle. Ни shared-памяти, ни __syncthreads.
//
// Один 16-элементный блок строки: 8 Б весов + байт скейла.
__device__ __forceinline__ float nvfp4_rg16_block(const unsigned char* wp,
                                                  const unsigned char* sp,
                                                  const float* x, int b,
                                                  float gs) {
    const unsigned long long w8 =
        *reinterpret_cast<const unsigned long long*>(wp + 8 * b);
    const float s = fp8_e4m3_to_f32((unsigned int)sp[b]) * gs;
    const float* xb = x + 16 * b;
    const float4 x0 = *reinterpret_cast<const float4*>(xb);
    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
    return (dot8_e2m1((unsigned int)w8, x0, x1)
          + dot8_e2m1((unsigned int)(w8 >> 32), x2, x3)) * s;
}

// Декод-GEMV: y[row] = gs · Σ_i e2m1(w) · e4m3(s) · x[i].
// ОДИН ВАРП НА СТРОКУ: лейн берёт блоки 16 весов с шагом 32 (соседние лейны
// читают соседние 8-байтные блоки — варп-загрузка 256 Б подряд), в конце —
// warp-shuffle; ни shared-памяти, ни __syncthreads.
//
// Замеры 11.12 на 5090 (8192×2048): этот вариант = 1018 ГБ/с; «пара блоков
// на лейн» (uint4, шаг 512 Б) = 647; «4 строки на варп» (x один раз на 4 dot)
// = 446 — register pressure съедает выигрыш. Следующий шаг полосы — M5.1
// (MMA/иная раскладка), не тюнинг этой петли.
// Выровнены: k % 128 == 0 (8-байтные загрузки), row_bytes = 9k/16 —
// проверяется в Rust-обёртке.
extern "C" __global__ void gemv_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int row_bytes, float gs)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const unsigned char* wp = w + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = wp + (size_t)(k >> 1);
    const int nb = k >> 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 64) {
        acc0 += nvfp4_rg16_block(wp, sp, x, b, gs);
        const int b2 = b + 32;
        if (b2 < nb) acc1 += nvfp4_rg16_block(wp, sp, x, b2, gs);
    }
    float acc = acc0 + acc1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

// y[t, r] = Σ_i a[row0+t, i] · deq(w, id·N + r, i); w — плоский [E·N, K].
// Строка весов выкладывается в shared коалесцированно, как в батчевом gemv.
extern "C" __global__ void inkling_expert_gemm_q_f32(
    const float* __restrict__ a,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int t, int row0, int k, int n, int id, int fmt, int row_bytes)
{
    extern __shared__ unsigned char shb[];
    const int row = blockIdx.y;
    const int r = blockIdx.x;
    const float* ar = a + (size_t)(row0 + row) * k;
    const unsigned char* wrow = w + (size_t)(id * n + r) * row_bytes;
    float acc = 0.0f;
    const bool stage = (row_bytes > 0) && (row_bytes <= 32768) && (fmt != 0);
    if (stage) {
        for (int j = threadIdx.x; j < row_bytes; j += blockDim.x) shb[j] = wrow[j];
        __syncthreads();
        for (int i = threadIdx.x; i < k; i += blockDim.x) acc += ar[i] * deq_elem(shb, i, fmt);
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) acc += ar[i] * deq_elem(wrow, i, fmt);
    }
    __shared__ float sh[32];
    acc = block_reduce_sum(acc, sh);
    if (threadIdx.x == 0) y[(size_t)row * n + r] = acc;
}

// Батчевый экспертный gemv: id пары — из ids (числа в f32), строка активации —
// p/k_used (per_slot = 0) или p (per_slot = 1).
// Экспертный gemv (упакованные веса): ОДИН БЛОК на строку весов, потоки делят
// k и складываются блочной редукцией. Прежняя схема (блок на пару, поток на
// строку, весь k в одном потоке) давала на декоде 8 блоков — ~0.02% пика.
// Строка весов сначала КОАЛЕСЦИРОВАННО выкладывается в shared (поток на байт
// с шагом blockDim), деквант читает уже shared. Вариант «8 строк на блок»
// пробовал — чуть хуже (амортизация накладных не перекрывает потерю
// параллелизма), поэтому RPB = 1.
#define INKLING_MV_ROWS_PER_BLOCK 1

extern "C" __global__ void inkling_experts_mv_q_f32(
    const float* __restrict__ a,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    float* __restrict__ y,
    int k_used, int k, int n, int per_slot, int fmt, int row_bytes)
{
    extern __shared__ unsigned char shb[];
    __shared__ float sh[32];
    const int p = blockIdx.y; // пара (token, slot)
    const int id = (int)ids[p];
    const int tok = p / k_used;
    const float* ar = a + (size_t)(per_slot ? p : tok) * k;
    const bool stage = (row_bytes > 0) && (row_bytes <= 32768) && (fmt != 0);
    const int r0 = blockIdx.x * INKLING_MV_ROWS_PER_BLOCK;
    for (int rr = 0; rr < INKLING_MV_ROWS_PER_BLOCK; ++rr) {
        const int r = r0 + rr;
        if (r >= n) break;
        const unsigned char* wrow = w + (size_t)(id * n + r) * row_bytes;
        float acc = 0.0f;
        if (stage && fmt == 3 && (k & 7) == 0 && blockDim.x == 256) {
            // IQ3_S: 8 весов на общий набор констант (см. iq3s_group8)
            for (int jb = threadIdx.x; jb < row_bytes; jb += blockDim.x) shb[jb] = wrow[jb];
            __syncthreads();
            const int ngroups = k >> 3;
            for (int g = (int)threadIdx.x; g < ngroups; g += (int)blockDim.x) {
                float d8[8];
                iq3s_group8(shb + (size_t)(g >> 5) * 110, g & 31, d8);
                const float* av = ar + (size_t)(g << 3);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc += av[j] * d8[j];
            }
        } else if (stage && fmt == 2 && (k & 7) == 0 && blockDim.x == 256) {
            // IQ4_NL: 8 весов на общий d (см. iq4nl_group8)
            for (int jb = threadIdx.x; jb < row_bytes; jb += blockDim.x) shb[jb] = wrow[jb];
            __syncthreads();
            const int ngroups = k >> 3;
            for (int g = (int)threadIdx.x; g < ngroups; g += (int)blockDim.x) {
                float d8[8];
                iq4nl_group8(shb + (size_t)(g >> 2) * 18, g & 3, d8);
                const float* av = ar + (size_t)(g << 3);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc += av[j] * d8[j];
            }
        } else if (stage) {
            for (int j = threadIdx.x; j < row_bytes; j += blockDim.x) shb[j] = wrow[j];
            __syncthreads();
            for (int i = threadIdx.x; i < k; i += blockDim.x) acc += ar[i] * deq_elem(shb, i, fmt);
        } else {
            for (int i = threadIdx.x; i < k; i += blockDim.x) acc += ar[i] * deq_elem(wrow, i, fmt);
        }
        acc = block_reduce_sum(acc, sh);
        if (threadIdx.x == 0) y[(size_t)p * n + r] = acc;
        __syncthreads();
    }
}

// Взвешенная сумма слотов: acc[t] = Σ_s w[t·k+s]·src[t·k+s] (порядок слотов
// по возрастанию — детерминизм).
extern "C" __global__ void inkling_moe_acc_f32(
    const float* __restrict__ src,
    const float* __restrict__ w,
    float* __restrict__ acc,
    int k_used, int e)
{
    int j = blockIdx.x;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        float s = 0.0f;
        for (int sl = 0; sl < k_used; ++sl) {
            s += w[j * k_used + sl] * src[(size_t)(j * k_used + sl) * e + i];
        }
        acc[(size_t)j * e + i] = s;
    }
}

// f32-вариант батчевого экспертного gemv (fmt=0: веса не упакованы).
extern "C" __global__ void inkling_experts_mv_plain_f32(
    const float* __restrict__ a,
    const float* __restrict__ w,
    const float* __restrict__ ids,
    float* __restrict__ y,
    int k_used, int k, int n, int per_slot)
{
    const int p = blockIdx.y;
    const int r = blockIdx.x;
    const int id = (int)ids[p];
    const int tok = p / k_used;
    const float* ar = a + (size_t)(per_slot ? p : tok) * k;
    const float* wrow = w + (size_t)(id * n + r) * k;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) acc += ar[i] * wrow[i];
    __shared__ float sh[32];
    acc = block_reduce_sum(acc, sh);
    if (threadIdx.x == 0) y[(size_t)p * n + r] = acc;
}
