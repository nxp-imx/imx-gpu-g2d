LOCAL_PATH := $(call my-dir)
include $(LOCAL_PATH)/../../../driver/Android.mk.def

G2D_LOCAL_PATH := $(LOCAL_PATH)
COMMITNR :=$(shell cd $(G2D_LOCAL_PATH)/../../../; git rev-parse HEAD | cut -c -7)

# Share library
include $(CLEAR_VARS)

LOCAL_SRC_FILES := \
	g2d.c \
	os/linux/g2d_utils.c

LOCAL_CFLAGS += $(CFLAGS)
LOCAL_CFLAGS += -DLINUX -Dgco2D_SetStateU32_Fix=0 -DgcdENABLE_VG=1 -Dg2dENABLE_VERSION_CHECK=0
LOCAL_CFLAGS += -DGIT_STRING=$(COMMITNR)
LOCAL_CFLAGS += -Wno-date-time

LOCAL_SHARED_LIBRARIES := libutils libc liblog libGAL libEGL libcutils

LOCAL_C_INCLUDES := $(LOCAL_PATH)/../include\
	$(LOCAL_PATH)/inc\
	$(AQROOT)/driver/android/gralloc \
	$(AQROOT)/sdk/inc \
	$(AQROOT)/hal/inc

USE_OPENCL ?= 1
ifeq (0, 1)
	LOCAL_CFLAGS += -DENABLE_OPENCL_CONVERSION=1
	LOCAL_CFLAGS += -DCL_TARGET_OPENCL_VERSION=120
	LOCAL_SHARED_LIBRARIES += libOpenCL
	LOCAL_SRC_FILES += g2d_ocl.c
endif
#CAL_C_INCLUDES += $(LOCAL_PATH)

ifeq ($(shell expr $(PLATFORM_SDK_VERSION) ">=" 29),1)
LOCAL_MODULE := libg2d-viv
else
LOCAL_MODULE := libg2d
endif

LOCAL_PRELINK_MODULE := false
LOCAL_MODULE_TAGS    := optional
LOCAL_VENDOR_MODULE  := true

include $(BUILD_SHARED_LIBRARY)
