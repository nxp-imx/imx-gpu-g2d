/*
 * Copyright 2021-2022, 2025 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <stdlib.h>
#include <limits.h>
#include <errno.h>
#include <stdio.h>
#include <stdatomic.h>
#ifdef ANDROID
#include <cutils/properties.h>
#endif

enum g2d_ocl_enabled { G2D_OCL_UNKNOWN, G2D_OCL_ENABLED, G2D_OCL_DISABLED };
static atomic_int g_g2d_ocl_status = G2D_OCL_UNKNOWN;
static int getSystemEnvInt(char *prop)
{
	int val;
#ifdef ANDROID
	char env[PROPERTY_VALUE_MAX];
	property_get("vendor.2d.ocl.enable", env, "1");
#else
	char *env;
	env = getenv(prop);
	if (!env)
		return 1;
#endif

	errno = 0; /* To distinguish success/failure after call */
	val = strtol(env, NULL, 10);
	if ((errno == ERANGE && (val == LONG_MAX || val == LONG_MIN))
			|| (errno != 0 && val == 0)) {
		return -EINVAL;
	}
	return val;
}

int isOCLEnabled()
{
	int status = atomic_load_explicit(&g_g2d_ocl_status,
			memory_order_acquire);

	if (status == G2D_OCL_UNKNOWN) {
		status = (0 != getSystemEnvInt("G2D_OCL_ENABLE"))?
			G2D_OCL_ENABLED : G2D_OCL_DISABLED;
		atomic_store_explicit(&g_g2d_ocl_status, status, memory_order_release);
	}
	return status == G2D_OCL_ENABLED;
}
