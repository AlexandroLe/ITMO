#ifndef INC_LOCK_FSM_H_
#define INC_LOCK_FSM_H_

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_PASSWORD_LEN 16

typedef enum {
    STATE_INPUT,            /* Ожидание ввода пароля */
    STATE_UNLOCKED,         /* Доступ разрешен */
    STATE_WRONG_FLASH,      /* Одиночная ошибка (мигание красным) */
    STATE_BLOCKED,          /* 3 ошибки: блокировка с миганием */
    STATE_SET_NEW_PASSWORD, /* Ввод нового пароля */
    STATE_CONFIRM_PASSWORD  /* Подтверждение (y/n) */
} LockState;

/* Структура для безопасного чтения состояния замка задачей отображения */
typedef struct {
    LockState state;
    char input_mask[MAX_PASSWORD_LEN + 1];
    char new_pass[MAX_PASSWORD_LEN + 1];
    uint32_t block_rem_sec;
} LockDisplayInfo;

/* Инициализация модуля замка */
void lock_fsm_init(void);

/* Обработка входящего символа / строки команд по UART */
void lock_fsm_process_char(char c);

/* Обновление логики (таймауты, анимации) */
void lock_fsm_update(uint32_t current_tick);

/* Получение снапшота данных для отрисовки на дисплее */
void lock_fsm_get_display_info(LockDisplayInfo *info);

#ifdef __cplusplus
}
#endif

#endif /* INC_LOCK_FSM_H_ */
