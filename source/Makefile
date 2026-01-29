# Copyright (C) 2013-2014 Freescale Semiconductor, Inc.
# Copyright 2021-2022, 2024 NXP

# SPDX-License-Identifier: BSD-3-Clause

# Linux build file for g2d library

.PHONY: clean

ifeq ($(ARCH), arm64-yocto)
ARCH_TYPE := arm64
CPU_TYPE := cortex-a53
CPU_ARCH := armv8-a
VIVANTE_ENABLE_VG := 0
USE_OPENCL ?= 1
else
ARCH_TYPE := arm
CPU_TYPE := cortex-a9
CPU_ARCH := armv7-a
VIVANTE_ENABLE_VG := 1
USE_OPENCL := 0
endif

OBJS := g2d.o os/linux/g2d_utils.o os/linux/g2d_allocator.o

#API version
SONAME_VERSION := 2
API_VERSION := $(SONAME_VERSION).5.0

#Library name used in application
LIBRARY := libg2d.so

#Make g2d wrapper with soname later
SONAME := $(LIBRARY).$(SONAME_VERSION)

#Change target as symlink, make target with new rule in wrapper later
#libg2d-viv.so -> libg2d-viv.so.x.y
TARGET := libg2d-viv.so.$(API_VERSION)

CFLAGS += -I $(ROOTFS_USR)/include/imx
CFLAGS += -I $(ROOTFS_USR)/include/drm
CFLAGS += -I $(ROOTFS_USR)/include/HAL
CFLAGS += -I ../include -fPIC -I $(ROOTFS_USR)/include -Dg2dENABLE_VG=$(VIVANTE_ENABLE_VG)
CFLAGS += -DgcdENABLE_VG=$(VIVANTE_ENABLE_VG)
CFLAGS += -DLINUX -Dg2dENABLE_VERSION_CHECK=0
CFLAGS += -I inc/
ifeq ($(USE_OPENCL), 1)
	CFLAGS += -DENABLE_OPENCL_CONVERSION=1
	CFLAGS += -DCL_TARGET_OPENCL_VERSION=120
	LDFLAGS += -lOpenCL
	OBJS += g2d_ocl.o
endif

ifeq ($(SDK_BUILD), 1)
LDFLAGS += -L $(SDK_DIR)/drivers -L $(ROOTFS_USR)/lib -lGAL
else
LDFLAGS += -L $(ROOTFS_USR)/lib -lGAL
endif

CC ?= $(CROSS_COMPILE)gcc --sysroot=$(ROOTFS)

COMMITNR=$(shell git log -n 1 --format=%h)
DIRTY=$(shell (git diff --quiet HEAD || echo '-dirty'))
CFLAGS += -DGIT_STRING=$(COMMITNR)$(DIRTY)

# build as shared library
$(TARGET): $(OBJS)
	$(CC) -shared -fPIC -Wl,-soname,$(SONAME) -o $@ $(OBJS) $(LDFLAGS)
	-@ln -s $@ $(SONAME)
	-@ln -s $(SONAME) $(LIBRARY)
ifeq ($(SDK_BUILD), 1)
	-@cp -af $@ $(SDK_DIR)/drivers/
	-@cp -af $(LIBRARY)* $(SDK_DIR)/drivers/
endif
	-@mkdir -p ../lib/
	-@cp -af $@ ../lib/
	-@cp -af $(LIBRARY)* ../lib/

clean:
	-@rm $(TARGET) $(LIBRARY)* $(OBJS)

%.o: %.c
	$(CC) $(CFLAGS) -o $@ -c $<
