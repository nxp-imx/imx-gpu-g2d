/*
 * Copyright (C) 2015-2016 Freescale Semiconductor, Inc.
 * Copyright 2021-2022 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef G2D_MACROS_H
#define G2D_MACROS_H

#ifdef ANDROID
#include <cutils/log.h>
#if defined(LOGE)
#define g2d_printf LOGE
#elif defined(ALOGE)
#define g2d_printf ALOGE
#endif
#elif defined(__QNXNTO__)
#include <sys/slog.h>
#include <sys/slogcodes.h>
#define g2d_printf(...)   slogf(_SLOG_SETCODE(_SLOGC_CHAR, 0), _SLOG_ERROR, ##__VA_ARGS__)
#else
#define g2d_printf(...) fprintf(stderr, __VA_ARGS__)
#endif

int isOCLEnabled();
#endif
