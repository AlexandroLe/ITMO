#include "lock_fsm.h"
#include "eeprom.h"
#include "led.h"
#include "uart_driver.h"
#include "cmsis_os.h"
#include <stdio.h>
#include <string.h>
#include <ctype.h>

extern osMutexId_t i2cMutexHandle;

#define DEFAULT_PASSWORD        "1234"
#define INPUT_TIMEOUT_MS        10000   /* 10 секунд на ввод */
#define OPEN_DURATION_MS        3000    /* 3 секунды замок открыт */
#define BLOCK_DURATION_MS       5000    /* 5 секунд блокировки после 3 ошибок */
#define MAX_WRONG_ATTEMPTS      3

static LockState s_state = STATE_INPUT;
static char s_master_password[MAX_PASSWORD_LEN + 1] = {0};
static char s_input_buffer[MAX_PASSWORD_LEN + 1] = {0};
static uint8_t s_input_len = 0;
static char s_new_pass_buffer[MAX_PASSWORD_LEN + 1] = {0};
static uint8_t s_new_pass_len = 0;

static uint8_t s_wrong_count = 0;
static uint32_t s_state_start_tick = 0;
static uint32_t s_last_char_tick = 0;

/* Буфер для накопления строки протокола по UART до \r или \n */
static char s_uart_cmd_buf[64];
static uint8_t s_uart_cmd_len = 0;

void lock_fsm_init(void)
{
    /* Загружаем мастер-пароль из EEPROM (по умолчанию "1234") под защитой мьютекса */
    if (i2cMutexHandle != NULL) osMutexAcquire(i2cMutexHandle, osWaitForever);
    eeprom_load_password(s_master_password, DEFAULT_PASSWORD);
    if (i2cMutexHandle != NULL) osMutexRelease(i2cMutexHandle);

    s_state = STATE_INPUT;
    s_input_len = 0;
    memset(s_input_buffer, 0, sizeof(s_input_buffer));
    s_wrong_count = 0;
    s_state_start_tick = HAL_GetTick();
    s_last_char_tick = HAL_GetTick();

    led_init();

    uart_driver_write_string("\r\n========================================\r\n");
    uart_driver_write_string(" SDK-1.1M FreeRTOS Code Lock (Variant 5)\r\n");
    uart_driver_write_string(" Master Password Loaded from EEPROM\r\n");
    uart_driver_write_string("========================================\r\n");
    uart_driver_write_string("STATUS:LOCKED\r\n");
    uart_driver_write_string("DISPLAY:____\r\n");
}

void lock_fsm_get_display_info(LockDisplayInfo *info)
{
    if (info == NULL) return;
    info->state = s_state;

    if (s_state == STATE_INPUT) {
        char mask[MAX_PASSWORD_LEN + 1] = {0};
        for (uint8_t i = 0; i < s_input_len; i++) {
            mask[i] = '*';
        }
        if (s_input_len == 0) {
            uint8_t target_len = (uint8_t)strlen(s_master_password);
            if (target_len < 1) target_len = 4;
            for (uint8_t i = 0; i < target_len; i++) {
                mask[i] = '_';
            }
        }
        strncpy(info->input_mask, mask, sizeof(info->input_mask) - 1);
    } else if (s_state == STATE_SET_NEW_PASSWORD) {
        if (s_new_pass_len == 0) {
            strcpy(info->new_pass, "____");
        } else {
            strncpy(info->new_pass, s_new_pass_buffer, sizeof(info->new_pass) - 1);
        }
    } else if (s_state == STATE_BLOCKED) {
        uint32_t el = HAL_GetTick() - s_state_start_tick;
        if (el < BLOCK_DURATION_MS) {
            info->block_rem_sec = (BLOCK_DURATION_MS - el) / 1000 + 1;
        } else {
            info->block_rem_sec = 0;
        }
    }
}

static void handle_command(const char *cmd)
{
    if (cmd == NULL || cmd[0] == '\0') return;

    /* 1. Пинг от GUI */
    if (strcmp(cmd, "PING") == 0) {
        uart_driver_write_string("PONG\r\n");
        return;
    }

    if (strcmp(cmd, "DUMP_EEPROM") == 0) {
        uint8_t d[16] = {0};
        if (i2cMutexHandle != NULL) osMutexAcquire(i2cMutexHandle, osWaitForever);
        bool ok = eeprom_read(0x00, d, 16);
        if (i2cMutexHandle != NULL) osMutexRelease(i2cMutexHandle);
        char msg[96];
        snprintf(msg, sizeof(msg), "EEPROM_OK=%d STR='%s' RAW: %02X %02X %02X %02X %02X %02X %02X %02X\r\nMASTER='%s'\r\n",
            (int)ok, (char*)d, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], s_master_password);
        uart_driver_write_string(msg);
        return;
    }

    /* 2. Запрос текущего статуса */
    if (strcmp(cmd, "GET_STATUS") == 0) {
        switch (s_state) {
            case STATE_UNLOCKED:
                uart_driver_write_string("STATUS:OK\r\n");
                break;
            case STATE_BLOCKED:
                uart_driver_write_string("STATUS:BLOCKED\r\n");
                break;
            case STATE_SET_NEW_PASSWORD:
            case STATE_CONFIRM_PASSWORD:
                uart_driver_write_string("STATUS:CONFIG\r\n");
                break;
            default:
                uart_driver_write_string("STATUS:LOCKED\r\n");
                break;
        }
        return;
    }

    /* 3. Смена мастер-пароля (Запись в EEPROM): "SET:<пароль>" или "SET_PASS:<пароль>" */
    if (strncmp(cmd, "SET:", 4) == 0 || strncmp(cmd, "SET_PASS:", 9) == 0) {
        const char *np = (strncmp(cmd, "SET:", 4) == 0) ? (cmd + 4) : (cmd + 9);
        size_t len = strlen(np);
        if (len >= 1 && len <= MAX_PASSWORD_LEN) {
            /* 1. Обновляем мастер-пароль в памяти FSM */
            strncpy(s_master_password, np, MAX_PASSWORD_LEN);
            s_master_password[MAX_PASSWORD_LEN] = '\0';

            /* 2. Сохраняем в энергонезависимую память EEPROM под защитой мьютекса */
            if (i2cMutexHandle != NULL) osMutexAcquire(i2cMutexHandle, osWaitForever);
            eeprom_save_password(s_master_password);
            if (i2cMutexHandle != NULL) osMutexRelease(i2cMutexHandle);

            s_state = STATE_INPUT;
            s_input_len = 0;
            uart_driver_write_string("STATUS:SAVED\r\n");
            uart_driver_write_string("DISPLAY:____\r\n");
        } else {
            uart_driver_write_string("STATUS:ERR_LEN\r\n");
        }
        return;
    }

    /* 4. Аутентификация: "AUTH:<пароль>" или "PASS:<пароль>" */
    if (strncmp(cmd, "AUTH:", 5) == 0 || strncmp(cmd, "PASS:", 5) == 0) {
        const char *entered = (strncmp(cmd, "AUTH:", 5) == 0) ? (cmd + 5) : (cmd + 5);
        if (s_state == STATE_BLOCKED) {
            uart_driver_write_string("STATUS:BLOCKED\r\nDISPLAY:BLOCKED\r\n");
            return;
        }

        if (strcasecmp(entered, s_master_password) == 0) {
            s_state = STATE_UNLOCKED;
            s_state_start_tick = HAL_GetTick();
            s_wrong_count = 0;
            s_input_len = 0;
            led_stop_effects();
            led_set(LED_GREEN, LED_STATE_ON);
            uart_driver_write_string("STATUS:OK\r\n");
            uart_driver_write_string("DISPLAY:OPENED\r\n");
        } else {
            s_wrong_count++;
            s_input_len = 0;
            memset(s_input_buffer, 0, sizeof(s_input_buffer));
            if (s_wrong_count >= MAX_WRONG_ATTEMPTS) {
                s_state = STATE_BLOCKED;
                s_state_start_tick = HAL_GetTick();
                led_start_blink(LED_RED, 200, BLOCK_DURATION_MS);
                uart_driver_write_string("STATUS:BLOCKED\r\n");
                uart_driver_write_string("DISPLAY:BLOCKED\r\n");
            } else {
                s_state = STATE_WRONG_FLASH;
                s_state_start_tick = HAL_GetTick();
                led_trigger_flash(LED_RED, 500);
                uart_driver_write_string("STATUS:ERR\r\n");
                uart_driver_write_string("DISPLAY:ERROR\r\n");
            }
        }
        return;
    }

    /* 5. Режим блокировки: никакие дальнейшие действия не обрабатываются */
    if (s_state == STATE_BLOCKED) {
        uart_driver_write_string("STATUS:BLOCKED\r\n");
        return;
    }

    /* 6. Интерактивная смена пароля по символу '+' */
    if (strcmp(cmd, "+") == 0) {
        s_state = STATE_SET_NEW_PASSWORD;
        s_new_pass_len = 0;
        memset(s_new_pass_buffer, 0, sizeof(s_new_pass_buffer));
        uart_driver_write_string("STATUS:ENTER_NEW_PASS\r\n");
        return;
    }

    /* 7. Подтверждение смены пароля (y/n) */
    if (s_state == STATE_CONFIRM_PASSWORD) {
        if (cmd[0] == 'y' || cmd[0] == 'Y') {
            strncpy(s_master_password, s_new_pass_buffer, MAX_PASSWORD_LEN);
            s_master_password[MAX_PASSWORD_LEN] = '\0';

            if (i2cMutexHandle != NULL) osMutexAcquire(i2cMutexHandle, osWaitForever);
            eeprom_save_password(s_master_password);
            if (i2cMutexHandle != NULL) osMutexRelease(i2cMutexHandle);

            s_state = STATE_INPUT;
            s_input_len = 0;
            uart_driver_write_string("STATUS:SAVED\r\n");
            uart_driver_write_string("DISPLAY:____\r\n");
        } else if (cmd[0] == 'n' || cmd[0] == 'N') {
            s_state = STATE_INPUT;
            s_input_len = 0;
            uart_driver_write_string("STATUS:CANCEL\r\n");
            uart_driver_write_string("DISPLAY:____\r\n");
        }
        return;
    }

    /* 8. Ввод нового пароля в интерактивном режиме */
    if (s_state == STATE_SET_NEW_PASSWORD) {
        size_t len = strlen(cmd);
        if (len >= 1 && len <= MAX_PASSWORD_LEN) {
            strncpy(s_new_pass_buffer, cmd, sizeof(s_new_pass_buffer) - 1);
            s_new_pass_buffer[sizeof(s_new_pass_buffer) - 1] = '\0';
            s_new_pass_len = (uint8_t)len;
            s_state = STATE_CONFIRM_PASSWORD;
            uart_driver_write_string("Make active? (y/n)\r\n");
        }
        return;
    }

    /* 9. Режим ввода пароля (STATE_INPUT) */
    if (s_state == STATE_INPUT) {
        /* Если пришел ровно 1 символ (посимвольный ввод из GUI on_key_type или терминала) */
        if (strlen(cmd) == 1 && isalnum((unsigned char)cmd[0])) {
            char c = cmd[0];
            s_last_char_tick = HAL_GetTick();

            uint8_t target_len = (uint8_t)strlen(s_master_password);
            char expected = (char)toupper((unsigned char)s_master_password[s_input_len]);
            char input_up = (char)toupper((unsigned char)c);

            if (input_up == expected) {
                s_input_buffer[s_input_len++] = c;
                led_trigger_flash(LED_YELLOW, 200);

                char disp_msg[32];
                snprintf(disp_msg, sizeof(disp_msg), "DISPLAY:%.*s\r\n", s_input_len, s_input_buffer);
                uart_driver_write_string(disp_msg);

                if (s_input_len >= target_len) {
                    s_state = STATE_UNLOCKED;
                    s_state_start_tick = HAL_GetTick();
                    s_wrong_count = 0;
                    s_input_len = 0;
                    led_stop_effects();
                    led_set(LED_GREEN, LED_STATE_ON);
                    uart_driver_write_string("STATUS:OK\r\n");
                    uart_driver_write_string("DISPLAY:OPENED\r\n");
                }
            } else {
                s_wrong_count++;
                s_input_len = 0;
                memset(s_input_buffer, 0, sizeof(s_input_buffer));
                if (s_wrong_count >= MAX_WRONG_ATTEMPTS) {
                    s_state = STATE_BLOCKED;
                    s_state_start_tick = HAL_GetTick();
                    led_start_blink(LED_RED, 200, BLOCK_DURATION_MS);
                    uart_driver_write_string("STATUS:BLOCKED\r\n");
                    uart_driver_write_string("DISPLAY:BLOCKED\r\n");
                } else {
                    s_state = STATE_WRONG_FLASH;
                    s_state_start_tick = HAL_GetTick();
                    led_trigger_flash(LED_RED, 500);
                    uart_driver_write_string("STATUS:ERR\r\n");
                    uart_driver_write_string("DISPLAY:ERROR\r\n");
                }
            }
            return;
        }

        /* Если пришла целая строка (например в терминале ввели "1234" и нажали Enter) */
        if (strlen(cmd) > 1) {
            if (strcasecmp(cmd, s_master_password) == 0) {
                s_state = STATE_UNLOCKED;
                s_state_start_tick = HAL_GetTick();
                s_wrong_count = 0;
                s_input_len = 0;
                led_stop_effects();
                led_set(LED_GREEN, LED_STATE_ON);
                uart_driver_write_string("STATUS:OK\r\n");
                uart_driver_write_string("DISPLAY:OPENED\r\n");
            } else {
                s_wrong_count++;
                s_input_len = 0;
                memset(s_input_buffer, 0, sizeof(s_input_buffer));
                if (s_wrong_count >= MAX_WRONG_ATTEMPTS) {
                    s_state = STATE_BLOCKED;
                    s_state_start_tick = HAL_GetTick();
                    led_start_blink(LED_RED, 200, BLOCK_DURATION_MS);
                    uart_driver_write_string("STATUS:BLOCKED\r\n");
                    uart_driver_write_string("DISPLAY:BLOCKED\r\n");
                } else {
                    s_state = STATE_WRONG_FLASH;
                    s_state_start_tick = HAL_GetTick();
                    led_trigger_flash(LED_RED, 500);
                    uart_driver_write_string("STATUS:ERR\r\n");
                    uart_driver_write_string("DISPLAY:ERROR\r\n");
                }
            }
            return;
        }
    }
}

void lock_fsm_process_char(char c)
{
    if (c == '\r' || c == '\n') {
        if (s_uart_cmd_len > 0) {
            s_uart_cmd_buf[s_uart_cmd_len] = '\0';
            handle_command(s_uart_cmd_buf);
            s_uart_cmd_len = 0;
        }
        return;
    }

    if (s_uart_cmd_len < sizeof(s_uart_cmd_buf) - 1) {
        s_uart_cmd_buf[s_uart_cmd_len++] = c;
    }
}

void lock_fsm_update(uint32_t current_tick)
{
    led_update(current_tick);

    switch (s_state) {
        case STATE_INPUT:
            if (s_input_len > 0 && (current_tick - s_last_char_tick >= INPUT_TIMEOUT_MS)) {
                s_input_len = 0;
                memset(s_input_buffer, 0, sizeof(s_input_buffer));
                uart_driver_write_string("STATUS:TIMEOUT\r\n");
                uart_driver_write_string("DISPLAY:____\r\n");
            }
            break;

        case STATE_UNLOCKED:
            if (current_tick - s_state_start_tick >= OPEN_DURATION_MS) {
                led_set(LED_GREEN, LED_STATE_OFF);
                s_state = STATE_INPUT;
                s_input_len = 0;
                uart_driver_write_string("STATUS:LOCKED\r\n");
                uart_driver_write_string("DISPLAY:____\r\n");
            }
            break;

        case STATE_WRONG_FLASH:
            if (current_tick - s_state_start_tick >= 1000) {
                s_state = STATE_INPUT;
                uart_driver_write_string("STATUS:LOCKED\r\n");
                uart_driver_write_string("DISPLAY:____\r\n");
            }
            break;

        case STATE_BLOCKED:
            if (current_tick - s_state_start_tick >= BLOCK_DURATION_MS) {
                s_wrong_count = 0;
                led_stop_effects();
                led_set(LED_RED, LED_STATE_OFF);
                s_state = STATE_INPUT;
                s_input_len = 0;
                uart_driver_write_string("STATUS:LOCKED\r\n");
                uart_driver_write_string("DISPLAY:____\r\n");
            }
            break;

        default:
            break;
    }
}
