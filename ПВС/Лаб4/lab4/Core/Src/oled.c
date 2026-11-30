#include "oled.h"

extern I2C_HandleTypeDef hi2c1;

static uint8_t OLED_Buffer[1024];

static OLED_t OLED;

void oled_i2c_recover(void)
{
    /* Аппаратный сброс контроллера I2C1 через RCC для вывода из зависшего состояния BUSY */
    __HAL_RCC_I2C1_FORCE_RESET();
    for (volatile int d = 0; d < 2000; d++) { __NOP(); }
    __HAL_RCC_I2C1_RELEASE_RESET();
    for (volatile int d = 0; d < 2000; d++) { __NOP(); }

    hi2c1.State = HAL_I2C_STATE_RESET;
    HAL_I2C_Init(&hi2c1);
}

static void oled_WriteCommand(uint8_t command) {
    if (HAL_I2C_Mem_Write(&hi2c1, OLED_I2C_ADDR, 0x00, 1, &command, 1, 15) != HAL_OK) {
        oled_i2c_recover();
    }
}

uint8_t oled_Init(void) {
    HAL_Delay(50);

    oled_WriteCommand(0xAE);
    oled_WriteCommand(0x20);
    oled_WriteCommand(0x10);
    oled_WriteCommand(0xB0);
    oled_WriteCommand(0xC8);
    oled_WriteCommand(0x00);
    oled_WriteCommand(0x10);
    oled_WriteCommand(0x40);
    oled_WriteCommand(0x81);
    oled_WriteCommand(0xFF);
    oled_WriteCommand(0xA1);
    oled_WriteCommand(0xA6);
    oled_WriteCommand(0xA8);
    oled_WriteCommand(0x3F);
    oled_WriteCommand(0xA4);
    oled_WriteCommand(0xD3);
    oled_WriteCommand(0x00);
    oled_WriteCommand(0xD5);
    oled_WriteCommand(0xF0);
    oled_WriteCommand(0xD9);
    oled_WriteCommand(0x22);
    oled_WriteCommand(0xDA);
    oled_WriteCommand(0x12);
    oled_WriteCommand(0xDB);
    oled_WriteCommand(0x20);
    oled_WriteCommand(0x8D);
    oled_WriteCommand(0x14);
    oled_WriteCommand(0xAF);

    oled_Fill(Black);
    oled_UpdateScreen();

    OLED.CurrentX = 0;
    OLED.CurrentY = 0;
    OLED.Initialized = 1;

    return 1;
}

void oled_Fill(OLED_COLOR color) {
    uint32_t i;
    for(i = 0; i < sizeof(OLED_Buffer); i++) {
        OLED_Buffer[i] = (color == Black) ? 0x00 : 0xFF;
    }
}

void oled_UpdateScreen(void) {
    uint8_t i;

    for (i = 0; i < 8; i++) {
        /* Отправляем команды адресации страницы единым пакетом */
        uint8_t cmds[3] = { (uint8_t)(0xB0 + i), 0x00, 0x10 };
        HAL_StatusTypeDef st = HAL_I2C_Mem_Write(&hi2c1, OLED_I2C_ADDR, 0x00, 1, cmds, 3, 20);
        if (st != HAL_OK) {
            oled_i2c_recover();
            return;
        }

        /* Отправляем 128 байт данных строки */
        st = HAL_I2C_Mem_Write(&hi2c1, OLED_I2C_ADDR, 0x40, 1, &OLED_Buffer[OLED_WIDTH * i], OLED_WIDTH, 40);
        if (st != HAL_OK) {
            oled_i2c_recover();
            return;
        }
    }
}

void oled_DrawPixel(uint8_t x, uint8_t y, OLED_COLOR color) {
    if (x >= OLED_WIDTH || y >= OLED_HEIGHT) {
        return;
    }

    if (OLED.Inverted) {
        color = (OLED_COLOR)!color;
    }

    if (color == White) {
        OLED_Buffer[x + (y / 8) * OLED_WIDTH] |= 1 << (y % 8);
    } else {
        OLED_Buffer[x + (y / 8) * OLED_WIDTH] &= ~(1 << (y % 8));
    }
}

void oled_DrawHLine(uint8_t x1, uint8_t x2, uint8_t y, OLED_COLOR color) {
    for(int i = x1; i <= x2; i++) {
        oled_DrawPixel(i, y, color);
    }
}

void oled_DrawVLine(uint8_t y1, uint8_t y2, uint8_t x, OLED_COLOR color) {
    for(int i = y1; i <= y2; i++) {
        oled_DrawPixel(x, i, color);
    }
}

void oled_DrawSquare(uint8_t x1, uint8_t x2, uint8_t y1, uint8_t y2, OLED_COLOR color) {
    oled_DrawHLine(x1, x2, y1, color);
    oled_DrawHLine(x1, x2, y2, color);
    oled_DrawVLine(y1, y2, x1, color);
    oled_DrawVLine(y1, y2, x2, color);
}

void oled_SetCursor(uint8_t x, uint8_t y) {
    OLED.CurrentX = x;
    OLED.CurrentY = y;
}

char oled_WriteChar(char ch, FontDef Font, OLED_COLOR color) {
    uint32_t i, b, j;

    if (OLED_WIDTH <= (OLED.CurrentX + Font.FontWidth) ||
        OLED_HEIGHT <= (OLED.CurrentY + Font.FontHeight)) {
        return 0;
    }

    for (i = 0; i < Font.FontHeight; i++) {
        b = Font.data[(ch - 32) * Font.FontHeight + i];
        for (j = 0; j < Font.FontWidth; j++) {
            if ((b << j) & 0x8000) {
                oled_DrawPixel(OLED.CurrentX + j, (OLED.CurrentY + i), (OLED_COLOR) color);
            } else {
                oled_DrawPixel(OLED.CurrentX + j, (OLED.CurrentY + i), (OLED_COLOR)!color);
            }
        }
    }

    OLED.CurrentX += Font.FontWidth;
    return ch;
}

char oled_WriteString(char* str, FontDef Font, OLED_COLOR color) {
    while (*str) {
        if (oled_WriteChar(*str, Font, color) != *str) {
            return *str;
        }
        str++;
    }
    return *str;
}

void oled_DrawBitmap(uint8_t* bmp, uint8_t x, uint8_t y, uint8_t w, uint8_t h) {
    uint8_t i, j, byteWidth = (w + 7) / 8;
    for (j = 0; j < h; j++) {
        for (i = 0; i < w; i++) {
            if (bmp[j * byteWidth + i / 8] & (128 >> (i & 7))) {
                oled_DrawPixel(x + i, y + j, White);
            }
        }
    }
}
