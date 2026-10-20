/*
 * Copyright (C) 2013-2014 Freescale Semiconductor, Inc.
 * Copyright 2021-2025 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
 *	g2d.c
 *	Gpu 2d file implements all related g2d api exposed to application
 *	History :
 *	Date(y.m.d)        Author            Version        Description
 *	2012-10-22         Li Xianzhong      0.1            Created
 *	2013-02-22         Li Xianzhong      0.2            g2d_copy API is added
 *	2013-03-21         Li Xianzhong      0.4            g2d clear/rotation/flip APIs are supported
 *	2013-04-09         Li Xianzhong      0.5            g2d alpha blending feature is enhanced
 *	2013-05-17         Li Xianzhong      0.6            support vg core in g2d library
 *	2013-12-23         Li Xianzhong      0.7            support blend dim feature
 *	2014-03-20         Li Xianzhong      0.8            support pre-multipied & de-mutlipy out alpha
 *  2015-04-10         Meng Mingming     0.9            support multiple source blit
 *  2015-11-03         Meng Mingming     1.0            support query 2D hardware type and feature
 *  2016-05-24         Meng Mingming     1.1            support get g2d_buf from dma fd
 *  2021-12-02         Li Xianzhong      2.0            support g2d fence sync extension
 *  2022-02-21         Tian Yuan         2.1            support convertion to RGB888 format
*/

#include <fcntl.h>
#include <stdbool.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include <unistd.h>
#include <sys/time.h>
#include <sys/mman.h>
#include <gc_hal.h>
#include <gc_hal_base.h>
#include <gc_hal_driver.h>
#include <gc_hal_raster.h>
#if g2dENABLE_VG
#include <gc_hal_engine_vg.h>
#endif
#if defined(LINUX) || defined(__QNX__)
#include <pthread.h>
#endif

#include "g2d.h"
#include "g2dExt.h"
#include "g2d_macros.h"
#include <inttypes.h>

#ifndef PAGE_SIZE
#define PAGE_SIZE 4096
#endif

#ifndef gcvVERSION_DATE
#define gcvVERSION_DATE      __DATE__
#endif

#ifndef gcvVERSION_TIME
#define gcvVERSION_TIME      __TIME__
#endif

#define IFACE_HEAD_SIZE (gcmPTR2SIZE(&((gcsHAL_INTERFACE*)0)->u))
#define IFACE_UNIT_SIZE(item) (IFACE_HEAD_SIZE + gcmSIZEOF(item))

#define _gcmTXT2STR(t) #t
#define gcmTXT2STR(t) _gcmTXT2STR(t)
const char * _G2D_VERSION = "\n\0$VERSION$"
                        gcmTXT2STR(gcvVERSION_MAJOR) "."
                        gcmTXT2STR(gcvVERSION_MINOR) "."
                        gcmTXT2STR(gcvVERSION_PATCH) ":"
                        gcmTXT2STR(gcvVERSION_BUILD)
#ifdef GIT_STRING
                        ":"gcmTXT2STR(GIT_STRING)
#endif
                        "$\n";

#if ENABLE_OPENCL_CONVERSION
struct g2dBuffersPoolBuf
{
    struct g2d_surfaceEx tmpSurf;
    struct g2d_buf *tmpBuf;
};

#define G2D_MAX_BUFFERPOOL_CNT 16

struct g2dBuffersPool
{
    struct g2dBuffersPoolBuf buffer[G2D_MAX_BUFFERPOOL_CNT];
    int cnt;
};
#endif

/* Filter blit block size: 5 or 9 */
#define gcdFILTER_BLOCK_SIZE    9

struct g2dContext
{
    /* Feature: 2D separated core? */
    gctBOOL                          separated2D;

    /*
       ** GC Objects.
    */

    /* OS object. */
    gcoOS                            os;

    /* HAL object. */
    gcoHAL                           hal;

    /* 2D Raster engine */
    gco2D                            engine2D;

    /* Alpha blending */
    gctBOOL                          blending;

    /* Global alpha enablement */
    gctBOOL                          global_alpha_enable;

    /* Dither */
    gctBOOL                          dither;

    /* Dim effect */
    gctBOOL                          blend_dim;

    /* blur effect */
    gctBOOL                          blur;

    /* YUV mode */
    enum g2d_cap_mode                yuv_mode;

    /* Current hardware type */
    enum g2d_hardware_type           current_type;

    /* 2D base address */
    gctUINT32                        baseAddress2D;

    /* Feature: 2D mirror externsion. */
    gctBOOL                          mirrorExt;

#if g2dENABLE_VG
    /* VG Raster engine */
    gcoVG                            engineVG;

    /* Feature: VG separated core? */
    gctBOOL                          separatedVG;

    /* VG base address */
    gctUINT32                        baseAddressVG;
#endif

    /* Clipping 2D flag */
    gctBOOL                          clipping2D;

    /* Clipping rectangle */
    gcsRECT                          clipRect2D;

    gctBOOL                          sync_g2d;

#if ENABLE_OPENCL_CONVERSION
    gctBOOL                         supportedCL;
    void                            *ocl_context;
    gctBOOL                         sync_cl;
    gctBOOL                         flag_release_temp_buf;
    struct g2dBuffersPool           bufsPool;
#endif
};

struct g2d_buf_context
{
    void *handle;
    int  cacheable;
    gctUINT32  physical;
};

#if ENABLE_OPENCL_CONVERSION
int g2d_init_opencl(void **context);
int g2d_sync_opencl(void *context);
int g2d_close_opencl(void *context);
int g2d_opencl_conversion(void *context, struct g2d_surface *src,
        struct g2d_surface *dst);
int g2d_opencl_convert_rgbx8888_to_rgb888(void *context, struct g2d_surface *src,
        struct g2d_surface *dst);
static void g2d_allocator_init(void);
static void g2d_allocator_close(void);
static struct g2d_buf * CacheGetPoolBuf(size_t const size);
static void CachePutPoolBuf(struct g2d_buf *const buf);

enum opencl_usage
{
     OCL_USAGE_NOT_SUPPORTED               = 0,
     OCL_USAGE_NV12_TO_YUV420              = 1,
     OCL_USAGE_YUYV_TO_YUV420              = 2,
     OCL_USAGE_RGBX8888_TO_RGB888          = 3,
     OCL_USAGE_NONRGBX8888_TO_RGB888       = 4,
};

static enum opencl_usage GetOpenCLBlitUsage( struct g2d_surfaceEx *srcEx,
        struct g2d_surfaceEx *dstEx)
{
    if (((G2D_RGBX8888 == srcEx->base.format) || (G2D_RGBA8888 == srcEx->base.format))
       && (G2D_RGB888 == dstEx->base.format)
       &&(srcEx->base.stride == dstEx->base.stride)
       &&(srcEx->base.height == dstEx->base.height))
    {
        return OCL_USAGE_RGBX8888_TO_RGB888;
    }
    else if (G2D_RGB888 == dstEx->base.format)
    {
        return OCL_USAGE_NONRGBX8888_TO_RGB888;
    }

    if ((srcEx->base.width != dstEx->base.width) ||
        (srcEx->base.height != dstEx->base.height))
    {
        return OCL_USAGE_NOT_SUPPORTED;
    }

    if ((G2D_YUYV == srcEx->base.format)
            && (G2D_I420 == dstEx->base.format))
    {
        return OCL_USAGE_YUYV_TO_YUV420;
    }
    else if ((G2D_NV12 == srcEx->base.format)
            && (G2D_I420 == dstEx->base.format))
    {
        return OCL_USAGE_NV12_TO_YUV420;
    }

    return OCL_USAGE_NOT_SUPPORTED;
}

/**
 * This function allocates a temporary surface and buffer.
 * The temporary buffer is used in some blit operation as a storage for a intermediate step (e.g. rotation of packed yuv buffers.
 * It will allocate a buffer to store the image data. The pointer to the buffer will be stored in a list of temporary buffers.
 * It will assign a structure describing the surface from the buffer pool.
 * The buffer will be released when during g2d_finish() call.
 * @param   context g2d context
 * @param   outSurf Output to store pointer to the temporary surface structure
 * @param   outBuf Output to store pointer to the temporary buffer structure
 * @param   size Input, size of the temporary buffer.
 * @return  Execution status.
 */
static inline int GetTemporarySurface(struct g2dContext * context, struct g2d_surfaceEx **outSurf, struct g2d_buf **outBuf, int size)
{
    struct g2d_buf *tmpBuf;

    if((outSurf == NULL) || (outBuf == NULL)) {
        return G2D_STATUS_FAIL;
    }

    /* Keeping just a limited number of temporary buffers to avoid memory overrun in case
     * of a large number of blits with a temporary buffer is issued.
     */
    if (context->bufsPool.cnt == G2D_MAX_BUFFERPOOL_CNT) {
        /* Finish all the pending blits and release all the temporary buffers */
        g2d_finish(context);
    }

    tmpBuf = CacheGetPoolBuf(size);
    if(!tmpBuf){
        g2d_printf("Fail to allocate physical memory for tmp buffer!\n");
        return G2D_STATUS_FAIL;
    }

    context->bufsPool.buffer[context->bufsPool.cnt].tmpBuf = tmpBuf;
    *outSurf = &context->bufsPool.buffer[context->bufsPool.cnt].tmpSurf;
    *outBuf = tmpBuf;
    context->bufsPool.cnt++;

    return G2D_STATUS_OK;
}

/**
 * This function will release all temporary buffers allocated.
 * @param   context g2d context
 * @return  Execution status.
 */
static inline void ReleaseTemporaryBuffs(struct g2dContext * context)
{
    int i;

    for (i = 0; i < context->bufsPool.cnt; i++) {
        CachePutPoolBuf(context->bufsPool.buffer[i].tmpBuf);
        context->bufsPool.buffer[i].tmpBuf = NULL;
    }
    context->bufsPool.cnt = 0;

}
#endif

int g2d_open(void **handle)
{
    gctINT i;
    gcsHAL_INTERFACE iface;
    gceSTATUS  status    = gcvSTATUS_OK;
    struct g2dContext * context = gcvNULL;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_INVALID;
    gctBOOL has2DPipe = gcvFALSE, hasVGPipe = gcvFALSE;
    gctSTRING env = gcvNULL;

    if(!handle)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    *handle = (void *)0x0;

    context = (struct g2dContext *)calloc(1, sizeof(struct g2dContext));
    if (!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    /* Initialize GC stuff. */
    /* Construct os object. */
    gcmONERROR(
        gcoOS_Construct(gcvNULL, &context->os));

    /* Construct hal object. */
    gcmONERROR(
        gcoHAL_Construct(gcvNULL, context->os, &context->hal));

#if g2dENABLE_VERSION_CHECK
    /* Query the kernel version number. */
    iface.command = gcvHAL_VERSION;
    gcmONERROR(gcoOS_DeviceControl(gcvNULL,
                                   IOCTL_GCHAL_INTERFACE,
                                   &iface, IFACE_HEAD_SIZE,
                                   &iface, IFACE_UNIT_SIZE(iface.u.Version)));

    /* Test if versions match. */
    if ((iface.u.Version.major != gcvVERSION_MAJOR)
         ||(iface.u.Version.minor != gcvVERSION_MINOR)
         ||(iface.u.Version.patch != gcvVERSION_PATCH)
         ||(iface.u.Version.build != gcvVERSION_BUILD)
    )
    {
         g2d_printf("g2d user version %d.%d.%d build %u %s %s\n",
                   gcvVERSION_MAJOR, gcvVERSION_MINOR, gcvVERSION_PATCH,
                   gcvVERSION_BUILD, gcvVERSION_DATE, gcvVERSION_TIME);
         g2d_printf("gpu kernel version %d.%d.%d build %u\n",
                   iface.u.Version.major, iface.u.Version.minor,
                   iface.u.Version.patch, iface.u.Version.build);

         gcmONERROR(gcvSTATUS_VERSION_MISMATCH);
    }
#endif

    /* Query chip info */
    iface.command = gcvHAL_CHIP_INFO;

    gcmONERROR(gcoOS_DeviceControl(gcvNULL,
                                   IOCTL_GCHAL_INTERFACE,
                                   &iface, IFACE_HEAD_SIZE,
                                   &iface, IFACE_UNIT_SIZE(iface.u.ChipInfo)));

    for (i = 0; i < iface.u.ChipInfo.count; i++)
    {
        switch (iface.u.ChipInfo.types[i])
        {
        case gcvHARDWARE_3D2D:
            has2DPipe = gcvTRUE;
            break;
        case gcvHARDWARE_2D:
            has2DPipe = gcvTRUE;
            context->separated2D = gcvTRUE;
            break;
#if g2dENABLE_VG
        case gcvHARDWARE_VG:
            hasVGPipe = gcvTRUE;
            context->separatedVG = gcvTRUE;
            break;
#endif
        default:
            break;
        }
    }

    /* Check 2D pipe existance. */
    if (has2DPipe == gcvFALSE && hasVGPipe == gcvFALSE)
    {
        g2d_printf("%s: 2D/VG PIPE not found!\n", __FUNCTION__);
        gcmONERROR(gcvSTATUS_NOT_SUPPORTED);
    }

    context->baseAddress2D = 0;

    /* Switch to 2D core if has separated 2D core. */
    if (has2DPipe)
    {
        if (context->separated2D)
        {
            /* Query current hardware type. */
            gcmONERROR(
                gcoHAL_GetHardwareType(context->hal, &currentType));

            gcmONERROR(
                gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_2D));
        }

        gcmONERROR(
            gcoOS_GetBaseAddress(gcvNULL, &context->baseAddress2D));

        /* Check mirror externsion. */
        context->mirrorExt =
            gcoHAL_IsFeatureAvailable(context->hal, gcvFEATURE_2D_MIRROR_EXTENSION);

        context->clipping2D = gcvFALSE;
    }

    /* Get gco2D object pointer. */
    gcmONERROR(
        gco2D_Construct(context->hal, &context->engine2D));

    if (has2DPipe && context->separated2D)
    {
        gcmVERIFY_OK(
          gcoHAL_SetHardwareType(gcvNULL, currentType));
    }

#if g2dENABLE_VG
    context->baseAddressVG = 0;

    /* Switch to VG core if has separated VG core. */
    if (hasVGPipe && context->separatedVG)
    {
       /* Query current hardware type. */
       gcmONERROR(
            gcoHAL_GetHardwareType(context->hal, &currentType));

        gcmONERROR(
            gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_VG));

        gcmONERROR(
            gcoOS_GetBaseAddress(gcvNULL, &context->baseAddressVG));

        /* Get gcoVG object pointer. */
        gcmONERROR(
            gcoHAL_GetVGEngine(context->hal, &context->engineVG));

        gcmVERIFY_OK(
           gcoHAL_SetHardwareType(gcvNULL, currentType));
    }
#endif

    if(has2DPipe)
    {
        context->current_type = G2D_HARDWARE_2D;
    }
#if g2dENABLE_VG
    else if(hasVGPipe)
    {
        context->current_type = G2D_HARDWARE_VG;
    }
#endif

    if (gcmIS_SUCCESS(gcoOS_GetEnv(gcvNULL, "G2D_YUV_COLOR_MODE", &env))
        && env
        && gcmIS_SUCCESS(gcoOS_StrCmp(env, "BT709")))
    {
        context->yuv_mode = G2D_YUV_BT_709;
    }
    else
    {
        context->yuv_mode = G2D_YUV_BT_601;
    }

    *handle = (void *)context;

    context->sync_g2d = 0;

#if ENABLE_OPENCL_CONVERSION
    context->sync_cl = 0;

    gcoHAL_GetHardwareType(context->hal, &currentType);
    gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_3D);

    if (isOCLEnabled()
	&& (gcvSTATUS_TRUE == gcoHAL_IsFeatureAvailable1(NULL, gcvFEATURE_PIPE_CL)))
    {
        if (G2D_STATUS_OK == g2d_init_opencl(&context->ocl_context))
        {
            context->supportedCL = gcvTRUE;
            context->flag_release_temp_buf = gcvTRUE;
            g2d_allocator_init();
        }
        else
        {
            goto OnError;
        }
    }
    gcoHAL_SetHardwareType(context->hal, currentType);

#endif

    return 0;

OnError:
    if (context != gcvNULL)
    {
        if (currentType != gcvHARDWARE_INVALID)
        {
            gcmVERIFY_OK(
                gcoHAL_SetHardwareType(gcvNULL, currentType));
        }

        if (context->hal != gcvNULL)
        {
            gcmVERIFY_OK(
                gcoHAL_Destroy(context->hal));

            gcmVERIFY_OK(
                gcoOS_Destroy(context->os));
        }

        free(context);
    }

    g2d_printf("%s: fail with status %d\n", __FUNCTION__, status);
    return -1;
}

int g2d_make_current(void *handle, enum g2d_hardware_type type)
{
    struct g2dContext * context = gcvNULL;

    context = (struct g2dContext *)handle;
    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(context->current_type == type) return 0;

    switch(type)
    {
    case G2D_HARDWARE_2D:
       if(context->engine2D)
       {
           context->current_type = type;
       }
       break;
#if g2dENABLE_VG
    case G2D_HARDWARE_VG:
       if(context->engineVG)
       {
           context->current_type = type;
       }
       break;
#endif
    default:
       g2d_printf("%s: unsupported hardware type %d\n", __FUNCTION__, type);
       return -1;
    }

    return 0;
}

static int g2d_clear_2d(void *handle, struct g2d_surface *area)
{
    gcsRECT  clrRect;
    gctUINT32 dstBits,clrColor = 0;
    gceSTATUS  status = gcvSTATUS_OK;
    gctINT clrWidth, clrHeight, clrStride;
    struct g2dContext * context = gcvNULL;
    gceSURF_FORMAT dstFormat = gcvSURF_UNKNOWN;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;

    context = (struct g2dContext *)handle;

    clrWidth = area->right - area->left;
    clrHeight = area->bottom - area->top;

    if(clrWidth <=0 || clrHeight <= 0)
    {
        g2d_printf("%s: Invalid clear rect, left %d, top %d, right %d, bottom %d!\n", __FUNCTION__, area->left, area->top, area->right, area->bottom);
        return -1;
    }

    clrStride = area->stride;
    if(clrStride <= 0) clrStride = clrWidth;

    switch(area->format)
    {
      case G2D_RGB565:
        dstBits = 16;
        dstFormat = gcvSURF_R5G6B5;
        break;
      case G2D_RGBA8888:
        dstBits = 32;
        dstFormat = gcvSURF_A8B8G8R8;
        break;
      case G2D_RGBX8888:
        dstBits = 32;
        dstFormat = gcvSURF_X8B8G8R8;
        break;
      case G2D_BGRA8888:
        dstBits = 32;
        dstFormat = gcvSURF_A8R8G8B8;
        break;
      case G2D_BGRX8888:
        dstBits = 32;
        dstFormat = gcvSURF_X8R8G8B8;
        break;
      case G2D_BGR565:
        dstBits = 16;
        dstFormat = gcvSURF_B5G6R5;
        break;
      case G2D_ARGB8888:
        dstBits = 32;
        dstFormat = gcvSURF_B8G8R8A8;
        break;
      case G2D_ABGR8888:
        dstBits = 32;
        dstFormat = gcvSURF_R8G8B8A8;
        break;
      case G2D_XRGB8888:
        dstBits = 32;
        dstFormat = gcvSURF_B8G8R8X8;
        break;
      case G2D_XBGR8888:
        dstBits = 32;
        dstFormat = gcvSURF_R8G8B8X8;
        break;
      case G2D_RGBA5551:
        dstBits = 16;
        dstFormat = gcvSURF_A1B5G5R5;
        break;
      case G2D_RGBX5551:
        dstBits = 16;
        dstFormat = gcvSURF_X1B5G5R5;
        break;
      case G2D_BGRA5551:
        dstBits = 16;
        dstFormat = gcvSURF_A1R5G5B5;
        break;
      case G2D_BGRX5551:
        dstBits = 16;
        dstFormat = gcvSURF_X1R5G5B5;
        break;
      case G2D_YUYV:
        dstBits = 16;
        dstFormat = gcvSURF_YUY2;
        break;
      case G2D_UYVY:
        dstBits = 16;
        dstFormat = gcvSURF_UYVY;
        break;
      default:
        g2d_printf("%s: surface format %d is not supported !\n", __FUNCTION__, area->format);
        return -1;
        break;
    }

    clrStride = clrStride * dstBits / 8;

    //convert to BGRA8888
    clrColor = ((area->clrcolor >> 16) & 0xff)
               | ((area->clrcolor & 0xff) << 16)
               | (area->clrcolor & 0xff00ff00);

    /* Set clear rect. */
    clrRect.left = area->left;
    clrRect.top = area->top;
    clrRect.right = area->right;
    clrRect.bottom = area->bottom;

    /* Set current hardware type to 2D. */
    if (context->separated2D)
    {
       /* Query current hardware type. */
       gcoHAL_GetHardwareType(context->hal, &currentType);

       gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_2D);
    }

    /* Disable alpha blending. */
    gcmONERROR(
        gco2D_DisableAlphaBlend(context->engine2D));

    /* No premultiply. */
    gcmONERROR(
        gco2D_SetPixelMultiplyModeAdvanced(context->engine2D,
                                           gcv2D_COLOR_MULTIPLY_DISABLE,
                                           gcv2D_COLOR_MULTIPLY_DISABLE,
                                           gcv2D_GLOBAL_COLOR_MULTIPLY_DISABLE,
                                           gcv2D_COLOR_MULTIPLY_DISABLE));

    /***************************************************************************
     ** Setup Target.
     */
    gcmONERROR(
          gco2D_SetTarget(context->engine2D,
                     area->planes[0] - context->baseAddress2D,
                     clrStride,
                     gcvSURF_0_DEGREE,
                     0));

    /* Set clip rectangle. */
    gcmONERROR(gco2D_SetClipping(context->engine2D, &clrRect));

    /* Perform a Clear. */
    gcmONERROR(
        gco2D_Clear(context->engine2D,
                    1U,
                    &clrRect,
                    clrColor,
                    0xCC,
                    0xCC,
                    dstFormat));

    if (context->separated2D)
    {
        gcmVERIFY_OK(
            gcoHAL_SetHardwareType(gcvNULL, currentType));
    }

    return 0;

OnError:
    if (context->separated2D)
    {
        gcmVERIFY_OK(
            gcoHAL_SetHardwareType(gcvNULL, currentType));
    }

    g2d_printf("%s: fail with status %d\n", __FUNCTION__, status);
    return -1;
}

#if g2dENABLE_VG
static gceSTATUS g2d_construct_vg_surface(void *handle, gcoSURF *vg_surf, struct g2d_surface *g2d_surf)
{
    gctUINT32 pixBits;
    gctUINT32 yuvBuffers[3];
    gcoSURF surface = gcvNULL;
    gctBOOL videoMode = gcvFALSE;
    gceSTATUS  status = gcvSTATUS_OK;
    struct g2dContext * context = gcvNULL;
    gceSURF_FORMAT pixFormat = gcvSURF_UNKNOWN;

    context = (struct g2dContext *)handle;

    if(vg_surf == gcvNULL || g2d_surf == NULL)
    {
        return gcvSTATUS_INVALID_ARGUMENT;
    }

    memset(&yuvBuffers[0], 0, sizeof(yuvBuffers));

    switch(g2d_surf->format)
    {
      case G2D_RGB565:
        pixBits = 16;
        pixFormat = gcvSURF_R5G6B5;
        break;
      case G2D_RGBA8888:
        pixBits = 32;
        pixFormat = gcvSURF_A8B8G8R8;
        break;
      case G2D_RGBX8888:
        pixBits = 32;
        pixFormat = gcvSURF_X8B8G8R8;
        break;
      case G2D_BGRA8888:
        pixBits = 32;
        pixFormat = gcvSURF_A8R8G8B8;
        break;
      case G2D_BGRX8888:
        pixBits = 32;
        pixFormat = gcvSURF_X8R8G8B8;
        break;
      case G2D_BGR565:
        pixBits = 16;
        pixFormat = gcvSURF_B5G6R5;
        break;
      case G2D_ARGB8888:
        pixBits = 32;
        pixFormat = gcvSURF_B8G8R8A8;
        break;
      case G2D_ABGR8888:
        pixBits = 32;
        pixFormat = gcvSURF_R8G8B8A8;
        break;
      case G2D_XRGB8888:
        pixBits = 32;
        pixFormat = gcvSURF_B8G8R8X8;
        break;
      case G2D_XBGR8888:
        pixBits = 32;
        pixFormat = gcvSURF_R8G8B8X8;
        break;
      case G2D_RGBA5551:
        pixBits = 16;
        pixFormat = gcvSURF_A1B5G5R5;
        break;
      case G2D_RGBX5551:
        pixBits = 16;
        pixFormat = gcvSURF_X1B5G5R5;
        break;
      case G2D_BGRA5551:
        pixBits = 16;
        pixFormat = gcvSURF_A1R5G5B5;
        break;
      case G2D_BGRX5551:
        pixBits = 16;
        pixFormat = gcvSURF_X1R5G5B5;
        break;
      case G2D_NV12:
        pixBits = 8;
        pixFormat = gcvSURF_NV12;
        yuvBuffers[0] = g2d_surf->planes[0] - context->baseAddressVG;
        yuvBuffers[1] = g2d_surf->planes[1] - context->baseAddressVG;
        videoMode = gcvTRUE;
        break;
      case G2D_YUYV:
        pixBits = 16;
        pixFormat = gcvSURF_YUY2;
        yuvBuffers[0] = g2d_surf->planes[0] - context->baseAddressVG;
        videoMode = gcvTRUE;
        break;
      case G2D_UYVY:
        pixBits = 16;
        pixFormat = gcvSURF_UYVY;
        yuvBuffers[0] = g2d_surf->planes[0] - context->baseAddressVG;
        videoMode = gcvTRUE;
        break;
      case G2D_NV16:
        pixBits = 8;
        pixFormat = gcvSURF_NV16;
        yuvBuffers[0] = g2d_surf->planes[0] - context->baseAddressVG;
        yuvBuffers[1] = g2d_surf->planes[1] - context->baseAddressVG;
        videoMode = gcvTRUE;
        break;
      default:
        g2d_printf("%s: surface format %d is not support by hardware vg !\n", __FUNCTION__, g2d_surf->format);
        return gcvSTATUS_INVALID_ARGUMENT;
        break;
    }

    gcmONERROR(
        gcoSURF_ConstructWrapper(gcvNULL,
		&surface
		));

    if(surface == gcvNULL)
    {
         return gcvSTATUS_OUT_OF_RESOURCES;
    }

    gcmONERROR(
        gcoSURF_SetOrientation(
		surface,
		gcvORIENTATION_BOTTOM_TOP
		));


    /* It's ok to always use videoMode, but we don't do that. */
    //yuvBuffers[0] = g2d_surf->planes[0] - context->baseAddressVG;
    //videoMode = gcvTRUE;
    if(videoMode == gcvTRUE)
    {
        gcmONERROR(
            gcoSURF_SetVideoBuffer(
                    surface,
                    gcvSURF_BITMAP,
                    pixFormat,
                    g2d_surf->width,
                    g2d_surf->height,
                    g2d_surf->stride * pixBits / 8,
                    gcvNULL,//no logical address input
                    &yuvBuffers[0]
		    ));
    }
    else
    {
        gcmONERROR(
            gcoSURF_SetBuffer(
                    surface,
                    gcvSURF_BITMAP,
                    pixFormat,
                    g2d_surf->stride * pixBits / 8,
                    (gctPOINTER)0x12345678,//avoid mapping crash in surfaceflinger
                    g2d_surf->planes[0] - context->baseAddressVG
		    ));

        /* Set the window. */
        gcmONERROR(
            gcoSURF_SetWindow(
                    surface,
                    0, 0,
                    g2d_surf->width,
                    g2d_surf->height
                    ));
        gcmONERROR(
            gcoSURF_Lock(surface, gcvNULL, gcvNULL));

    }

    gcmONERROR(
        gcoSURF_SetColorType(
		surface,
		gcvSURF_COLOR_UNKNOWN
		));

    *vg_surf = surface;

    return status;

OnError:

    if(surface)
    {
        gcoSURF_Unlock(surface, gcvNULL);
         gcoSURF_Destroy(surface);
    }

    return status;
}

static int g2d_clear_vg(void *handle, struct g2d_surface *area)
{
    gcoSURF vg_surface;
    gctINT clrWidth, clrHeight;
    gceSTATUS  status = gcvSTATUS_OK;
    struct g2dContext * context = gcvNULL;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;

    context = (struct g2dContext *)handle;

    clrWidth = area->right - area->left;
    clrHeight = area->bottom - area->top;

    if(clrWidth <=0 || clrHeight <= 0)
    {
        g2d_printf("%s: Invalid clear rect, left %d, top %d, right %d, bottom %d!\n", __FUNCTION__, area->left, area->top, area->right, area->bottom);
        return -1;
    }

    /* Set current hardware type to VG. */
    if (context->separatedVG)
    {
       /* Query current hardware type. */
       gcoHAL_GetHardwareType(context->hal, &currentType);

       gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_VG);
    }

    gcmONERROR(
        g2d_construct_vg_surface(handle, &vg_surface,
                area
                ));

    gcmONERROR(
        gcoVG_SetTarget(
		context->engineVG, vg_surface, gcvORIENTATION_BOTTOM_TOP
		));

    gcmONERROR(
        gcoVG_EnableMask(
		context->engineVG, gcvFALSE
		));

    gcmONERROR(
        gcoVG_SetImageMode(
		context->engineVG, gcvVG_IMAGE_NONE
		));

    gcmONERROR(
	gcoVG_SetBlendMode(
		context->engineVG, gcvVG_BLEND_SRC
		));

    gcmONERROR(
        gcoVG_EnableScissor(
		context->engineVG, gcvFALSE
		));

    gcmONERROR(
	gcoVG_EnableColorTransform(
		context->engineVG, gcvFALSE
		));

    gcmONERROR(
	gcoVG_SetSolidPaint(
		context->engineVG,
		area->clrcolor & 0xff,
		(area->clrcolor >> 8) & 0xff,
		(area->clrcolor >> 16) & 0xff,
		(area->clrcolor >> 24) & 0xff
		));

    gcmONERROR(
	gcoVG_Clear(
		context->engineVG,
		area->left,
		area->top,
		clrWidth, clrHeight
		));

    gcmONERROR(
        gcoSURF_Destroy((gcoSURF) vg_surface));

    if (context->separatedVG)
    {
        gcmVERIFY_OK(
            gcoHAL_SetHardwareType(gcvNULL, currentType));
    }

    return 0;

OnError:
    if (context->separatedVG)
    {
        gcmVERIFY_OK(
            gcoHAL_SetHardwareType(gcvNULL, currentType));
    }

    g2d_printf("%s: fail with status %d\n", __FUNCTION__, status);
    return -1;
}
#endif

int g2d_clear(void *handle, struct g2d_surface *area)
{
    struct g2dContext * context = (struct g2dContext *)handle;

    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(!area)
    {
        g2d_printf("%s: Invalid area parameter!\n", __FUNCTION__);
        return -1;
    }

#if g2dENABLE_VG
    if(context->current_type == G2D_HARDWARE_VG)
    {
        if((area->planes[0] - context->baseAddress2D) & 0x80000000)
        {
            //roll back to 2D when the address is mapped by 3D MMU
            g2d_make_current(handle, G2D_HARDWARE_2D);
        }
    }
#endif

    context->sync_g2d = 1;

    switch(context->current_type)
    {
    case G2D_HARDWARE_2D:
    default:
        return g2d_clear_2d(handle, area);
        break;
#if g2dENABLE_VG
    case G2D_HARDWARE_VG:
        return g2d_clear_vg(handle, area);
        break;
#endif
    }

    return 0;
}

int g2d_query_hardware(void *handle, enum g2d_hardware_type type, int *available)
{

    struct g2dContext * context = (struct g2dContext *)handle;
    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(!available) return -1;

    switch(type)
    {
    case G2D_HARDWARE_2D:
        *available = (context->engine2D != gcvNULL) ? 1 : 0;
        break;
#if g2dENABLE_VG
    case G2D_HARDWARE_VG:
        *available = (context->engineVG != gcvNULL) ? 1 : 0;
        break;
#endif
    default:
        *available = 0;
        break;
    }

    return 0;
}

int g2d_query_feature(void *handle, enum g2d_feature feature, int *available)
{
    struct g2dContext * context = (struct g2dContext *)handle;

    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(!available) return -1;

    switch(feature)
    {
    case G2D_SCALING:
    case G2D_SRC_YUV:
        *available = 1;
        break;
    case G2D_ROTATION:
        *available = (context->current_type == G2D_HARDWARE_2D) ? 1 : 0;
        break;
    case G2D_DST_YUV:
    case G2D_MULTI_SOURCE_BLT:
        *available = ((context->current_type == G2D_HARDWARE_2D) &&
                     (gcoHAL_IsFeatureAvailable(gcvNULL, gcvFEATURE_2D_MULTI_SOURCE_BLT_EX) ||
	              gcoHAL_IsFeatureAvailable(gcvNULL, gcvFEATURE_2D_MULTI_SOURCE_BLT_EX2))) ? 1 : 0;
        break;
    case G2D_FAST_CLEAR:
        *available = ((context->current_type == G2D_HARDWARE_2D) &&
                     (gcoHAL_IsFeatureAvailable(gcvNULL, gcvFEATURE_2D_FAST_CLEAR) ||
	              gcoHAL_IsFeatureAvailable(gcvNULL, gcvFEATURE_2D_FC_SOURCE))) ? 1 : 0;
        break;
    case G2D_WARP_DEWARP:
        *available = 0;
        break;
    default:
        break;
    }

    return 0;
}

int g2d_query_cap(void *handle, enum g2d_cap_mode cap, int *enable)
{
    struct g2dContext * context = (struct g2dContext *)handle;

    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(!enable) return 0;

    *enable = gcvFALSE; /* Set the enable flag to gcvFALSE by default to cover unsupported capabilities */

    switch(cap)
    {
    case G2D_BLEND:
        *enable = (int)(context->blending == gcvTRUE);
        break;
    case G2D_GLOBAL_ALPHA:
        *enable = (int)(context->global_alpha_enable == gcvTRUE);
        break;
    case G2D_DITHER:
        *enable = (int)(context->dither == gcvTRUE);
        break;
    case G2D_BLEND_DIM:
        *enable = (int)(context->blend_dim == gcvTRUE);
        break;
    case G2D_YUV_BT_601:
    case G2D_YUV_BT_709:
        *enable = (int)(context->yuv_mode == cap);
         break;
    case G2D_YUV_BT_601FR:
    case G2D_YUV_BT_709FR:
    case G2D_WARPING:
         return G2D_STATUS_NOT_SUPPORTED;
         break;
    default:
        break;
    }

    return 0;

}
int g2d_enable(void *handle, enum g2d_cap_mode cap)
{
    struct g2dContext * context = (struct g2dContext *)handle;

    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    switch(cap)
    {
    case G2D_BLEND:
        context->blending = gcvTRUE;
        break;
    case G2D_GLOBAL_ALPHA:
        context->global_alpha_enable = gcvTRUE;
        break;
    case G2D_DITHER:
        context->dither = gcvTRUE;
        if(context->current_type == G2D_HARDWARE_2D)
        {
            gco2D_EnableDither(context->engine2D, gcvTRUE);
        }
#if g2dENABLE_VG
        else if(context->current_type == G2D_HARDWARE_VG)
        {
            gcoVG_EnableDither(context->engineVG, gcvTRUE);
        }
#endif
        break;
    case G2D_BLEND_DIM:
        context->blend_dim = gcvTRUE;
        break;
    case  G2D_BLUR:
        context->blur = gcvTRUE;
        break;
    case G2D_YUV_BT_601:
    case G2D_YUV_BT_709:
        context->yuv_mode = cap;
        break;
    case G2D_YUV_BT_601FR:
    case G2D_YUV_BT_709FR:
    case G2D_WARPING:
        return G2D_STATUS_NOT_SUPPORTED;
    default:
        break;
    }

    return 0;
}
int g2d_disable(void *handle, enum g2d_cap_mode cap)
{
    struct g2dContext * context = (struct g2dContext *)handle;

    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    switch(cap)
    {
    case G2D_BLEND:
        context->blending = gcvFALSE;
        break;
    case G2D_GLOBAL_ALPHA:
        context->global_alpha_enable = gcvFALSE;
        break;
    case G2D_DITHER:
        context->dither = gcvFALSE;
        if(context->current_type == G2D_HARDWARE_2D)
        {
            gco2D_EnableDither(context->engine2D, gcvFALSE);
        }
#if g2dENABLE_VG
        else if(context->current_type == G2D_HARDWARE_VG)
        {
            gcoVG_EnableDither(context->engineVG, gcvFALSE);
        }
#endif
        break;
    case G2D_BLEND_DIM:
        context->blend_dim = gcvFALSE;
        break;
    case G2D_BLUR:
        context->blur = gcvFALSE;
        break;
    default:
        break;
    }

    return 0;
}

static gctBOOL
_HasAlpha(
    IN gceSURF_FORMAT Format
    )
{
    return (Format == gcvSURF_R5G6B5) ? gcvFALSE
         : (
               (Format == gcvSURF_A8R8G8B8)
            || (Format == gcvSURF_A8B8G8R8)
            || (Format == gcvSURF_B8G8R8A8)
            || (Format == gcvSURF_R8G8B8A8)
           );
}

int g2d_set_clipping(void *handle, int left, int top, int right, int bottom)
{
    struct g2dContext * context = gcvNULL;

    context = (struct g2dContext *)handle;
    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(left >= right || top >= bottom)
    {
        g2d_printf("%s: Invalid clipping rect, left %d, top %d, right %d, bottom %d\n", __FUNCTION__, left, top, right, bottom);
        return -1;
    }

    context->clipRect2D.left = left;
    context->clipRect2D.top = top;
    context->clipRect2D.right = right;
    context->clipRect2D.bottom = bottom;

    context->clipping2D = gcvTRUE;

    return 0;
}

static int g2d_blit_2d(void *handle, struct g2d_surfaceEx *srcEx, struct g2d_surfaceEx *dstEx)
{
    gctADDRESS physAddress;
    gctBOOL hMirror, vMirror;
    gctUINT32 srcBits, dstBits;
    gctBOOL tsEnabled = gcvFALSE;
    gctBOOL filterblit = gcvFALSE;
    gctBOOL stretchblit = gcvFALSE;
    enum g2d_tiling srcG2dTiling;
    gceTILING srcTile, dstTile;
    gceSURF_ROTATION srcRot, dstRot;
    gctUINT32 Stride,uStride,vStride;
    gcsRECT srcRect, dstRect, subRect;
    gceSTATUS  status    = gcvSTATUS_OK;
    struct g2dContext * context = gcvNULL;
    gceSURF_FORMAT srcFormat = gcvSURF_UNKNOWN;
    gceSURF_FORMAT dstFormat = gcvSURF_UNKNOWN;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;
    gce2D_YUV_COLOR_MODE yuvMode = gcv2D_YUV_601;

    context = (struct g2dContext *)handle;

    struct g2d_surface *src = (struct g2d_surface *)srcEx;
    struct g2d_surface *dst = (struct g2d_surface *)dstEx;

    srcBits = 8;
    uStride = vStride = 0;

    switch(src->format)
    {
      case G2D_RGB565:
        srcBits = 16;
        srcFormat = gcvSURF_R5G6B5;
        break;
      case G2D_RGBA8888:
        srcBits = 32;
        srcFormat = gcvSURF_A8B8G8R8;
        break;
      case G2D_RGBX8888:
        srcBits = 32;
        srcFormat = gcvSURF_X8B8G8R8;
        break;
      case G2D_BGRA8888:
        srcBits = 32;
        srcFormat = gcvSURF_A8R8G8B8;
        break;
      case G2D_BGRX8888:
        srcBits = 32;
        srcFormat = gcvSURF_X8R8G8B8;
        break;
      case G2D_BGR565:
        srcBits = 16;
        srcFormat = gcvSURF_B5G6R5;
        break;
      case G2D_ARGB8888:
        srcBits = 32;
        srcFormat = gcvSURF_B8G8R8A8;
        break;
      case G2D_ABGR8888:
        srcBits = 32;
        srcFormat = gcvSURF_R8G8B8A8;
        break;
      case G2D_XRGB8888:
        srcBits = 32;
        srcFormat = gcvSURF_B8G8R8X8;
        break;
      case G2D_XBGR8888:
        srcBits = 32;
        srcFormat = gcvSURF_R8G8B8X8;
        break;
      case G2D_RGBA5551:
        srcBits = 16;
        srcFormat = gcvSURF_A1B5G5R5;
        break;
      case G2D_RGBX5551:
        srcBits = 16;
        srcFormat = gcvSURF_X1B5G5R5;
        break;
      case G2D_BGRA5551:
        srcBits = 16;
        srcFormat = gcvSURF_A1R5G5B5;
        break;
      case G2D_BGRX5551:
        srcBits = 16;
        srcFormat = gcvSURF_X1R5G5B5;
        break;
      case G2D_NV12:
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_NV12;
        uStride = src->stride;
        break;
      case G2D_NV21:
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_NV21;
        uStride = src->stride;
        break;
      case G2D_I420:
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_I420;
        uStride = vStride = src->stride / 2;
        break;
      case G2D_YV12:
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_YV12;
        uStride = vStride = src->stride / 2;
        break;
      case G2D_YUYV:
        srcBits = 16;
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_YUY2;
        break;
      case G2D_YVYU:
        srcBits = 16;
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_YVYU;
        break;
      case G2D_UYVY:
        srcBits = 16;
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_UYVY;
        break;
      case G2D_VYUY:
        srcBits = 16;
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_VYUY;
        break;
      case G2D_NV16:
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_NV16;
        uStride = src->stride;
        break;
      case G2D_NV61:
        filterblit = gcvTRUE;
        srcFormat = gcvSURF_NV61;
        uStride = src->stride;
        break;
      default:
        g2d_printf("%s: Invalid src format %d!\n", __FUNCTION__, src->format);
        return -1;
        break;
    }

    if(context->blend_dim && (srcBits != 32 || filterblit == gcvTRUE))
    {
        g2d_printf("%s: invalid color format for dim blit !\n", __FUNCTION__);
        return -1;
    }

    dstBits = 8;

    switch(dst->format)
    {
      case G2D_RGB565:
        dstBits = 16;
        dstFormat = gcvSURF_R5G6B5;
        break;
      case G2D_RGBA8888:
        dstBits = 32;
        dstFormat = gcvSURF_A8B8G8R8;
        break;
      case G2D_RGBX8888:
        dstBits = 32;
        dstFormat = gcvSURF_X8B8G8R8;
        break;
      case G2D_BGRA8888:
        dstBits = 32;
        dstFormat = gcvSURF_A8R8G8B8;
        break;
      case G2D_BGRX8888:
        dstBits = 32;
        dstFormat = gcvSURF_X8R8G8B8;
        break;
      case G2D_BGR565:
        dstBits = 16;
        dstFormat = gcvSURF_B5G6R5;
        break;
      case G2D_ARGB8888:
        dstBits = 32;
        dstFormat = gcvSURF_B8G8R8A8;
        break;
      case G2D_ABGR8888:
        dstBits = 32;
        dstFormat = gcvSURF_R8G8B8A8;
        break;
      case G2D_XRGB8888:
        dstBits = 32;
        dstFormat = gcvSURF_B8G8R8X8;
        break;
      case G2D_XBGR8888:
        dstBits = 32;
        dstFormat = gcvSURF_R8G8B8X8;
        break;
      case G2D_RGBA5551:
        dstBits = 16;
        dstFormat = gcvSURF_A1B5G5R5;
        break;
      case G2D_RGBX5551:
        dstBits = 16;
        dstFormat = gcvSURF_X1B5G5R5;
        break;
      case G2D_BGRA5551:
        dstBits = 16;
        dstFormat = gcvSURF_A1R5G5B5;
        break;
      case G2D_BGRX5551:
        dstBits = 16;
        dstFormat = gcvSURF_X1R5G5B5;
        break;
      case G2D_YUYV:
        dstBits = 16;
        dstFormat = gcvSURF_YUY2;
        filterblit = gcoHAL_IsFeatureAvailable(context->hal, gcvFEATURE_2D_ONE_PASS_FILTER) == gcvSTATUS_TRUE;
        break;
      case G2D_UYVY:
        dstBits = 16;
        dstFormat = gcvSURF_UYVY;
        filterblit = gcoHAL_IsFeatureAvailable(context->hal, gcvFEATURE_2D_ONE_PASS_FILTER) == gcvSTATUS_TRUE;
        break;
      case G2D_NV12:
        if (srcFormat != gcvSURF_YUY2)
        {
            g2d_printf("%s: Invalid src format %d for dst format %d!\n", __FUNCTION__, src->format, dst->format);
            return -1;
        }
        dstFormat = gcvSURF_NV12;
        uStride = dst->stride;
        break;
      case G2D_NV21:
        if (srcFormat != gcvSURF_YUY2)
        {
            g2d_printf("%s: Invalid src format %d for dst format %d!\n", __FUNCTION__, src->format, dst->format);
            return -1;
        }
        dstFormat = gcvSURF_NV21;
        uStride = dst->stride;
        break;
      case G2D_YV12:
        if (srcFormat != gcvSURF_YUY2)
        {
            g2d_printf("%s: Invalid src format %d for dst format %d!\n", __FUNCTION__, src->format, dst->format);
            return -1;
        }
        dstFormat = gcvSURF_YV12;
        uStride = vStride = dst->stride / 2;
        break;
      case G2D_NV16:
        if (srcFormat != gcvSURF_YUY2)
        {
            g2d_printf("%s: Invalid src format %d for dst format %d!\n", __FUNCTION__, src->format, dst->format);
            return -1;
        }
        dstFormat = gcvSURF_NV16;
        uStride = dst->stride;
        break;
      case G2D_NV61:
        if (srcFormat != gcvSURF_YUY2)
        {
            g2d_printf("%s: Invalid src format %d for dst format %d!\n", __FUNCTION__, src->format, dst->format);
            return -1;
        }
        dstFormat = gcvSURF_NV61;
        uStride = dst->stride;
        break;
      default:
        g2d_printf("%s, line%d: Invalid dst format %d!\n", __FUNCTION__, __LINE__, dst->format);
        return -1;
        break;
    }

    srcTile = gcvLINEAR;
    dstTile = gcvLINEAR;

    srcG2dTiling = srcEx->tiling;
    if (srcG2dTiling & G2D_TILED_STATUS)
    {
        tsEnabled = gcvTRUE;
        srcG2dTiling &= ~G2D_TILED_STATUS;
    }

    switch(srcG2dTiling)
    {
    case G2D_LINEAR:
    default:
        srcTile = gcvLINEAR;
        break;
    case G2D_TILED:
        srcTile = gcvTILED;
        break;
    case G2D_SUPERTILED:
        srcTile = gcvSUPERTILED;
        break;
    }

    switch(dstEx->tiling)
    {
    case G2D_LINEAR:
    default:
        dstTile = gcvLINEAR;
        break;
    case G2D_TILED:
        dstTile = gcvTILED;
        break;
    case G2D_SUPERTILED:
        dstTile = gcvSUPERTILED;
        break;
    }

    hMirror  = gcvFALSE;
    vMirror  = gcvFALSE;

    srcRot = gcvSURF_0_DEGREE;
    dstRot = gcvSURF_0_DEGREE;

    switch(src->rot)
    {
      case G2D_ROTATION_0:
      default:
        srcRect.left = src->left;
        srcRect.top = src->top;
        srcRect.right = src->right;
        srcRect.bottom = src->bottom;

        break;
      case G2D_ROTATION_90:
        srcRect.left = src->top;
        srcRect.top = src->width - src->right;
        srcRect.right = src->bottom;
        srcRect.bottom = src->width - src->left;

        srcRot = gcvSURF_90_DEGREE;
        break;
      case G2D_ROTATION_180:
        srcRect.left = src->width - src->right;
        srcRect.top = src->height - src->bottom;
        srcRect.right = src->width - src->left;
        srcRect.bottom = src->height - src->top;

        srcRot = gcvSURF_180_DEGREE;
        break;
      case G2D_ROTATION_270:
        srcRect.left = src->height - src->bottom;
        srcRect.top = src->left;
        srcRect.right = src->height - src->top;
        srcRect.bottom = src->right;

        srcRot = gcvSURF_270_DEGREE;
        break;
      case G2D_FLIP_H:
        srcRect.left = src->left;
        srcRect.top = src->top;
        srcRect.right = src->right;
        srcRect.bottom = src->bottom;

        hMirror = gcvTRUE;
        break;
      case G2D_FLIP_V:
        srcRect.left = src->left;
        srcRect.top = src->top;
        srcRect.right = src->right;
        srcRect.bottom = src->bottom;

        vMirror = gcvTRUE;
        break;
    }

    switch(dst->rot)
    {
      case G2D_ROTATION_0:
      default:
        dstRect.left = dst->left;
        dstRect.top = dst->top;
        dstRect.right = dst->right;
        dstRect.bottom = dst->bottom;

        if(context->clipping2D)
        {
            subRect = context->clipRect2D;
        }
        break;
      case G2D_ROTATION_90:
        dstRect.left = dst->top;
        dstRect.top = dst->width - dst->right;
        dstRect.right = dst->bottom;
        dstRect.bottom = dst->width - dst->left;

        if(context->clipping2D)
        {
            subRect.left = context->clipRect2D.top;
            subRect.top  = dst->width - context->clipRect2D.right;
            subRect.right = context->clipRect2D.bottom;
            subRect.bottom = dst->width - context->clipRect2D.left;
        }

        dstRot = gcvSURF_90_DEGREE;
        break;
      case G2D_ROTATION_180:
        dstRect.left = dst->width - dst->right;
        dstRect.top = dst->height - dst->bottom;
        dstRect.right = dst->width - dst->left;
        dstRect.bottom = dst->height - dst->top;

        if(context->clipping2D)
        {
            subRect.left = dst->width - context->clipRect2D.right;
            subRect.top  = dst->height - context->clipRect2D.bottom;
            subRect.right = dst->width - context->clipRect2D.left;
            subRect.bottom = dst->height - context->clipRect2D.top;
        }

        dstRot = gcvSURF_180_DEGREE;
        break;
      case G2D_ROTATION_270:
        dstRect.left = dst->height - dst->bottom;
        dstRect.top = dst->left;
        dstRect.right = dst->height - dst->top;
        dstRect.bottom = dst->right;

        if(context->clipping2D)
        {
            subRect.left = dst->height - context->clipRect2D.bottom;
            subRect.top  = context->clipRect2D.left;
            subRect.right = dst->height - context->clipRect2D.top;
            subRect.bottom = context->clipRect2D.right;
        }

        dstRot = gcvSURF_270_DEGREE;
        break;
      case G2D_FLIP_H:
        dstRect.left = dst->left;
        dstRect.top = dst->top;
        dstRect.right = dst->right;
        dstRect.bottom = dst->bottom;

        if(context->clipping2D)
        {
            subRect = context->clipRect2D;
        }

        hMirror = gcvTRUE;
        break;
      case G2D_FLIP_V:
        dstRect.left = dst->left;
        dstRect.top = dst->top;
        dstRect.right = dst->right;
        dstRect.bottom = dst->bottom;

        if(context->clipping2D)
        {
            subRect = context->clipRect2D;
        }

        vMirror = gcvTRUE;
        break;
    }

    switch (context->yuv_mode)
    {
      case G2D_YUV_BT_709:
        yuvMode = gcv2D_YUV_709;
        break;
      case G2D_YUV_BT_601:
      default:
        yuvMode = gcv2D_YUV_601;
        break;
    }

    if (gcoHAL_IsFeatureAvailable(gcvNULL, gcvFEATURE_2D_YUV_MODE))
    {
        gcmONERROR(
            gco2D_SetYUVColorMode(context->engine2D, yuvMode));
    }

    if((srcRect.right-srcRect.left != dstRect.right-dstRect.left)
       || (srcRect.bottom-srcRect.top != dstRect.bottom-dstRect.top))
    {
        if(filterblit == gcvFALSE)
        {
            //the workaround for pioneer test case, blit one pixel line
            if((srcRect.right-srcRect.left == 1 || srcRect.bottom-srcRect.top == 1) && context->clipping2D == gcvFALSE)
            {
                stretchblit = gcvTRUE;
            }
            else
            {
                filterblit = gcvTRUE;
            }
        }
    }

    if(context->blend_dim)
    {
        filterblit = gcvFALSE;
    }

    if(context->blur)
    {
        filterblit = gcvTRUE;
    }

    /* Set current hardware type to 2D. */
    if (context->separated2D)
    {
       /* Query current hardware type. */
       gcoHAL_GetHardwareType(context->hal, &currentType);

       gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_2D);
    }

    /* Setup source index. */
    gcmONERROR(
        gco2D_SetCurrentSourceIndex(context->engine2D, 0U));

    if (gcoHAL_IsFeatureAvailable(context->hal, gcvFEATURE_2D_SUPER_TILE_V3))
    {
        gcmONERROR(
            gco2D_SetStateU32(context->engine2D, gcv2D_STATE_SUPER_TILE_VERSION,  gcv2D_SUPER_TILE_VERSION_V3));
    }

    if(context->blending || context->blend_dim)
    {
       /***************************************************************************
       ** Alpha blending and premultiply parametes.
       */

       /* Alpha blending mode. */
       gceSURF_PIXEL_ALPHA_MODE         srcAlphaMode = gcvSURF_PIXEL_ALPHA_STRAIGHT;
       gceSURF_PIXEL_ALPHA_MODE         dstAlphaMode = gcvSURF_PIXEL_ALPHA_STRAIGHT;

       /* Perpixel alpha premultiply. */
       gce2D_PIXEL_COLOR_MULTIPLY_MODE  srcPremultSrcAlpha = gcv2D_COLOR_MULTIPLY_DISABLE;
       gce2D_PIXEL_COLOR_MULTIPLY_MODE  dstPremultDstAlpha = gcv2D_COLOR_MULTIPLY_DISABLE;

       /* Global alpha blending mode. */
       gceSURF_GLOBAL_ALPHA_MODE        srcGlobalAlphaMode = gcvSURF_GLOBAL_ALPHA_OFF;
       gceSURF_GLOBAL_ALPHA_MODE        dstGlobalAlphaMode = gcvSURF_GLOBAL_ALPHA_OFF;

       /* Global alpha premultiply. */
       gce2D_GLOBAL_COLOR_MULTIPLY_MODE srcPremultGlobalMode = gcv2D_GLOBAL_COLOR_MULTIPLY_DISABLE;
       //gce2D_GLOBAL_COLOR_MULTIPLY_MODE dstPremultGlobalMode = gcv2D_GLOBAL_COLOR_MULTIPLY_DISABLE;

       /* Dest global alpha demultiply. */
       gce2D_PIXEL_COLOR_MULTIPLY_MODE  dstDemultDstAlpha = gcv2D_COLOR_MULTIPLY_DISABLE;

       /* Blend factor. */
       gceSURF_BLEND_FACTOR_MODE        srcFactorMode = gcvSURF_BLEND_ONE;
       gceSURF_BLEND_FACTOR_MODE        dstFactorMode = gcvSURF_BLEND_ONE;

       /* Global alpha value. */
       gctUINT32                        srcGlobalAlpha = 0xFF000000;
       gctUINT32                        dstGlobalAlpha = 0xFF000000;

       /* Get perpixelAlpha enabling state. */
       gctBOOL perpixelAlpha = _HasAlpha(srcFormat);

       switch(src->blendfunc & 0xf)
       {
          case G2D_ZERO://Cs = Cs * 0
             srcFactorMode        = gcvSURF_BLEND_ZERO;
             break;
          case G2D_ONE: //Cs = Cs * 1
             srcFactorMode        = gcvSURF_BLEND_ONE;
             if(perpixelAlpha && (src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
             {
                 srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
             }
             break;
          case G2D_SRC_ALPHA://Cs = Cs * As * 1
             srcFactorMode        = gcvSURF_BLEND_ONE;
             if(perpixelAlpha)
             {
                 srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
                 if(src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA)
                 {
                    g2d_printf("%s: G2D_PRE_MULTIPLIED_ALPHA should not be set with G2D_SRC_ALPHA, ignored\n", __FUNCTION__);
                 }
             }
             break;
          case G2D_ONE_MINUS_SRC_ALPHA://Cs = Cs * (1 - As) * 1
             srcFactorMode        = gcvSURF_BLEND_ONE;
             if(perpixelAlpha)
             {
                 srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 srcAlphaMode         = gcvSURF_PIXEL_ALPHA_INVERSED;
             }
             break;
          case G2D_DST_ALPHA://Cs = Cs * Ad
             srcFactorMode        = gcvSURF_BLEND_STRAIGHT;
             if(perpixelAlpha && (src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
             {
                 srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
             }

             break;
          case G2D_ONE_MINUS_DST_ALPHA://Cs = Cs * (1 - Ad)
             srcFactorMode        = gcvSURF_BLEND_INVERSED;
             if(perpixelAlpha && (src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
             {
                 srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
             }
             break;
          default:
             srcFactorMode        = gcvSURF_BLEND_ONE;
             break;
       }

       if(context->global_alpha_enable && src->global_alpha < 0xFF)
       {
           srcPremultGlobalMode = gcv2D_GLOBAL_COLOR_MULTIPLY_ALPHA;
           srcGlobalAlpha       = src->global_alpha << 24;

           if(perpixelAlpha)
           {
               srcGlobalAlphaMode   = gcvSURF_GLOBAL_ALPHA_SCALE;
           }
           else
           {
               srcGlobalAlphaMode   = gcvSURF_GLOBAL_ALPHA_ON;
           }
       }

       perpixelAlpha = _HasAlpha(dstFormat);

       switch(dst->blendfunc & 0xf)
       {
          case G2D_ZERO://Cd = Cd * 0
             dstFactorMode        = gcvSURF_BLEND_ZERO;
             break;
          case G2D_ONE://Cd = Cd * 1
             dstFactorMode        = gcvSURF_BLEND_ONE;
             if(perpixelAlpha && (dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
             {
                 dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
             }
             break;
          case G2D_SRC_ALPHA://Cd = Cd * As
             dstFactorMode        = gcvSURF_BLEND_STRAIGHT;
             if(perpixelAlpha && (dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
             {
                 dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
             }
             break;
          case G2D_ONE_MINUS_SRC_ALPHA://Cd = Cd * (1 - As)
             dstFactorMode        = gcvSURF_BLEND_INVERSED;
             if(perpixelAlpha && (dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
             {
                 dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                 dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
             }
             break;
          case G2D_DST_ALPHA://Cd = Cd * Ad * 1
             dstFactorMode        = gcvSURF_BLEND_ONE;
             if(perpixelAlpha)
             {
                dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
                if(dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA)
                {
                    g2d_printf("%s: G2D_PRE_MULTIPLIED_ALPHA should not be set with G2D_DST_ALPHA, ignored\n", __FUNCTION__);
                }
             }
             break;
          case G2D_ONE_MINUS_DST_ALPHA://Cd = Cd * (1 - Ad) * 1
             dstFactorMode        = gcvSURF_BLEND_ONE;
             if(perpixelAlpha)
             {
                dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                dstAlphaMode         = gcvSURF_PIXEL_ALPHA_INVERSED;
             }
             break;
          default:
             dstFactorMode        = gcvSURF_BLEND_ONE;
             break;
       }

       if(dst->blendfunc & G2D_DEMULTIPLY_OUT_ALPHA)
       {
           dstDemultDstAlpha = gcv2D_COLOR_MULTIPLY_ENABLE;
       }

#if 0 //dst global alpha does not work on gc320
       if(context->global_alpha_enable && dst->global_alpha < 0xFF)
       {
           dstPremultGlobalMode = gcv2D_GLOBAL_COLOR_MULTIPLY_ALPHA;
           dstGlobalAlpha       = dst->global_alpha << 24;

           if(perpixelAlpha)
           {
               dstGlobalAlphaMode   = gcvSURF_GLOBAL_ALPHA_SCALE;
           }
           else
           {
               dstGlobalAlphaMode   = gcvSURF_GLOBAL_ALPHA_ON;
           }
       }
#endif
       gcmONERROR(
            gco2D_EnableAlphaBlendAdvanced(context->engine2D,
                                           srcAlphaMode,
                                           dstAlphaMode,
                                           srcGlobalAlphaMode,
                                           dstGlobalAlphaMode,
                                           srcFactorMode,
                                           dstFactorMode));

       gcmONERROR(
            gco2D_SetPixelMultiplyModeAdvanced(context->engine2D,
                                               srcPremultSrcAlpha,
                                               dstPremultDstAlpha,
                                               srcPremultGlobalMode,
                                               dstDemultDstAlpha));

       gcmONERROR(
            gco2D_SetSourceGlobalColorAdvanced(context->engine2D,
                                               srcGlobalAlpha));

       gcmONERROR(
            gco2D_SetTargetGlobalColorAdvanced(context->engine2D,
                                               dstGlobalAlpha));
    }
    else
    {
       /* Disable alhpa blending. */
       gcmONERROR(
            gco2D_DisableAlphaBlend(context->engine2D));


       /* Disable premultiply. */
       gcmONERROR(
            gco2D_SetPixelMultiplyModeAdvanced(context->engine2D,
                     gcv2D_COLOR_MULTIPLY_DISABLE,
                     gcv2D_COLOR_MULTIPLY_DISABLE,
                     gcv2D_GLOBAL_COLOR_MULTIPLY_DISABLE,
                     gcv2D_COLOR_MULTIPLY_DISABLE));
    }

    /* Setup mirror. */
    gcmONERROR(
       gco2D_SetBitBlitMirror(context->engine2D,
                              hMirror,
                              vMirror));

    /* Setup tile status. */
    if (gcoHAL_IsFeatureAvailable(context->hal, gcvFEATURE_2D_SUPER_TILE_V3))
    {
        if (tsEnabled)
        {
            gceCHIPMODEL chipModel;
            gctUINT32 chipRevision;

            gcmONERROR(gcoHAL_QueryChipIdentity(context->hal,
                                                &chipModel,
                                                &chipRevision,
                                                gcvNULL,
                                                gcvNULL));

            if (chipModel == gcv520 && chipRevision == 0x5341 && filterblit) {
                /* m865 2d not support filterblit with fastclear(tilestatus) */
                filterblit = gcvFALSE;
                stretchblit = gcvTRUE;
            }

            gcmONERROR(
                    gco2D_SetSourceTileStatus(context->engine2D,
                                              gcv2D_TSC_ENABLE,
                                              srcFormat,
                                              srcEx->ts.fc_value,
                                              srcEx->ts.ts_addr));
        }
        else
        {
            gcmONERROR(
                    gco2D_SetSourceTileStatus(context->engine2D,
                                              gcv2D_TSC_DISABLE,
                                              srcFormat,
                                              0,
                                              0));
        }
    }
    /** Setup Target */
    if(filterblit == gcvFALSE)
    {
        Stride = dst->stride * dstBits / 8;

        physAddress = dst->planes[0] - context->baseAddress2D;

        gcmONERROR(
            gco2D_SetGenericTarget(context->engine2D,
                                  &physAddress,
                                  1U,
                                  &Stride,
                                  1U,
                                  dstTile,
                                  dstFormat,
                                  dstRot,
                                  dst->width,
                                  dst->height));
    }

    if(filterblit == gcvTRUE)
    {
        gctADDRESS src_planes[3];
        gctUINT32 src_strides[3];
        gctADDRESS dst_planes[3];
        gctUINT32 dst_strides[3];

        if(context->blur == gcvFALSE)
        {
            gctFLOAT hFactor = (gctFLOAT)(srcRect.right  - srcRect.left)
                                        / (gctFLOAT) (dstRect.right  - dstRect.left);

            gctFLOAT vFactor = (gctFLOAT)(srcRect.bottom - srcRect.top)
                                        / (gctFLOAT) (dstRect.bottom - dstRect.top);

            gctINT hKernel = (hFactor == 1.0f / 1) ? 1U
                            : (hFactor >= 1.0f / 2) ? 3U : 9U;

            gctINT vKernel = (vFactor == 1.0f / 1) ? 1U
                            : (vFactor >= 1.0f / 2) ? 3U : 9U;

#if defined(ANDROID)
            /* Force using one pass filter to avoid 2D access temp buffer for secure video playback */
            if ((srcFormat == gcvSURF_NV12 || srcFormat == gcvSURF_YV12 || srcFormat == gcvSURF_I420) &&
                (dstFormat == gcvSURF_A8B8G8R8 || dstFormat == gcvSURF_X8B8G8R8 || dstFormat == gcvSURF_R5G6B5)) {
                if (hKernel == 9U) hKernel = 5U;
                if (vKernel == 9U) vKernel = 5U;
            }
#endif

            if (dstFormat == gcvSURF_YUY2 || dstFormat == gcvSURF_UYVY)
            {
                /* Enable one pass filter */
                hKernel = vKernel = 3U;
            }

            /* Set kernel size. */
            gcmONERROR(gco2D_SetKernelSize(context->engine2D, hKernel, vKernel));

            gcmONERROR(
                    gco2D_SetFilterType(context->engine2D,
                                        gcvFILTER_SYNC));
        }
        else
        {
            /* Blur blit. */
            gcmONERROR(
                    gco2D_SetKernelSize(context->engine2D, gcdFILTER_BLOCK_SIZE, gcdFILTER_BLOCK_SIZE));

            gcmONERROR(
                    gco2D_SetFilterType(context->engine2D, gcvFILTER_BLUR));
        }

        /* Mirror in dstRect instead of dstSubRect. */
#if gco2D_SetStateU32_Fix
        {
            gctUINT32 Value = 1U;
            gcmVERIFY_OK(
                    gco2D_SetStateU32(context->engine2D,
                                  gcv2D_STATE_SPECIAL_FILTER_MIRROR_MODE, &Value));
        }
#else
        gcmVERIFY_OK(
                gco2D_SetStateU32(context->engine2D,
                              gcv2D_STATE_SPECIAL_FILTER_MIRROR_MODE, 1U));
#endif

        if (!context->mirrorExt && (hMirror || vMirror))
        {
            gcsRECT tmpRect = srcRect;

            if (hMirror && vMirror)
            {
                /* Use 180 degree rotation to simulate. */
                srcRot = gcvSURF_180_DEGREE;
                srcRect.left   = src->width  - tmpRect.right;
                srcRect.top    = src->height - tmpRect.bottom;
                srcRect.right  = src->width  - tmpRect.left;
                srcRect.bottom = src->height - tmpRect.top;
            }
            else if (hMirror)
            {
                /* Use FLIP_X to simulate. */
                srcRot = gcvSURF_FLIP_X;
                srcRect.left   = src->width  - tmpRect.right;
                srcRect.right  = src->width  - tmpRect.left;
            }
            else /* if (vMirror) */
            {
                /* Use FLIP_Y to simulate. */
                srcRot = gcvSURF_FLIP_Y;
                srcRect.top    = src->height - tmpRect.bottom;
                srcRect.bottom = src->height - tmpRect.top;
            }

            /* Disable source mirror. */
           hMirror = vMirror = 0;

           /* Setup mirror. */
           gcmONERROR(
               gco2D_SetBitBlitMirror(context->engine2D,
                                      hMirror,
                                      vMirror));
        }

        if(context->clipping2D)
        {
            subRect.left -= dstRect.left;
            subRect.top -= dstRect.top;
            subRect.right -= dstRect.left;
            subRect.bottom -= dstRect.top;
        }
        if(context->blur && !(context->clipping2D))
        {
            subRect.left  = 0;
            subRect.top   = 0;
            subRect.right = dstRect.right - dstRect.left;
            subRect.bottom = dstRect.bottom - dstRect.top;
        }

        src_planes[0] = src->planes[0] - context->baseAddress2D;
        src_planes[1] = src->planes[1] - context->baseAddress2D;
        src_planes[2] = src->planes[2] - context->baseAddress2D;

        src_strides[0] = src->stride * srcBits / 8;
        src_strides[1] = uStride * srcBits / 8;
        src_strides[2] = vStride * srcBits / 8;

        dst_planes[0] = dst->planes[0] - context->baseAddress2D;
        dst_planes[1] = dst->planes[1] - context->baseAddress2D;
        dst_planes[2] = dst->planes[2] - context->baseAddress2D;

        dst_strides[0] = dst->stride * dstBits / 8;
        dst_strides[1] = uStride * dstBits / 8;
        dst_strides[2] = vStride * dstBits / 8;

        /* Trigger filter blit. */
        gcmONERROR(
                gco2D_FilterBlitEx2(context->engine2D,
                                   &src_planes[0],
                                   3U,
                                   &src_strides[0],
                                   3U,
                                   srcTile,
                                   srcFormat,
                                   srcRot,
                                   src->width,
                                   src->height,
                                   &srcRect,
                                   &dst_planes[0],
                                   3U,
                                   &dst_strides[0],
                                   3U,
                                   dstTile,
                                   dstFormat,
                                   dstRot,
                                   dst->width,
                                   dst->height,
                                   &dstRect,
                                   context->clipping2D ? &subRect : gcvNULL));


        if(context->blur)
        {
            gcmONERROR(
                gco2D_FilterBlitEx2(context->engine2D,
                                    &dst_planes[0],
                                    3U,
                                    &dst_strides[0],
                                    3U,
                                    dstTile,
                                    dstFormat,
                                    gcvSURF_0_DEGREE,
                                    dst->width,
                                    dst->height,
                                    &dstRect,
                                    &dst_planes[0],
                                    3U,
                                    &dst_strides[0],
                                    3U,
                                    dstTile,
                                    dstFormat,
                                    gcvSURF_0_DEGREE,
                                    dst->width,
                                    dst->height,
                                    &dstRect,
                                    &subRect));

        }

    }
    else if(stretchblit)
    {
        gctUINT32 hFactor,vFactor;
        gctADDRESS srcAddress = src->planes[0] - context->baseAddress2D;
        gctUINT32 srcStride = src->stride * srcBits / 8;

        gcmVERIFY_OK(
            gco2D_CalcStretchFactor(context->engine2D,
                                    srcRect.right - srcRect.left,
                                    dstRect.right - dstRect.left,
                                    &hFactor));

        gcmVERIFY_OK(
            gco2D_CalcStretchFactor(context->engine2D,
                                    srcRect.bottom - srcRect.top,
                                    dstRect.bottom - dstRect.top,
                                    &vFactor));

        /* Set source address. */
        gcmONERROR(
            gco2D_SetGenericSource(context->engine2D,
                                   &srcAddress,
                                   1,
                                   &srcStride,
                                   1,
                                   srcTile,
                                   srcFormat,
                                   srcRot,
                                   src->width,
                                   src->height));
        /* Set source rect. */
        gcmONERROR(gco2D_SetSource(context->engine2D, &srcRect));

        /* Update stretch factors. */
        gcmONERROR(
            gco2D_SetStretchFactors(context->engine2D,
                                    hFactor,
                                    vFactor));
        /* Set clip rectangle. */
        gcmONERROR(gco2D_SetClipping(context->engine2D, &dstRect));

        /* StretchBlit. */
        gcmONERROR(
            gco2D_StretchBlit(context->engine2D,
                                  1U,
                                  &dstRect,
                                  0xCC,
                                  0xCC,
                                  dstFormat));
    }
    else if(context->blend_dim)
    {
        gcmONERROR(
            gco2D_LoadSolidBrush(context->engine2D,
                                 srcFormat,
                                 gcvTRUE,
                                 src->clrcolor,
                                 -1));


        gcmONERROR(gco2D_SetClipping(context->engine2D, context->clipping2D ? &subRect : & dstRect));

        /* Do bit blit. */
        gcmONERROR(
            gco2D_Blit(context->engine2D,
                       1U,
                       &dstRect,
                       0xF0,
                       0xF0,//patcopy, see http://technet.microsoft.com/en-us/library/dd145130
                       dstFormat));
    }
    else
    {
        /* Set source address. */
        Stride = src->stride * srcBits / 8;

        physAddress = src->planes[0] - context->baseAddress2D;

        gcmONERROR(
            gco2D_SetGenericSource(context->engine2D,
                                   &physAddress,
                                   1U,
                                   &Stride,
                                   1U,
                                   srcTile,
                                   srcFormat,
                                   srcRot,
                                   src->width,
                                   src->height));

        gcmONERROR(gco2D_SetSource(context->engine2D, &srcRect));

        gcmONERROR(gco2D_SetClipping(context->engine2D, context->clipping2D ? &subRect : & dstRect));

        /* Do bit blit. */
        gcmONERROR(
                 gco2D_Blit(context->engine2D,
				    1U,
				    &dstRect,
				    0xCC,
				    0xCC,
				    dstFormat));
    }

    if (context->separated2D)
    {
        gcoHAL_SetHardwareType(context->hal, currentType);
    }
    context->clipping2D = gcvFALSE;

    return 0;

OnError:

    if (context->separated2D)
    {
        gcoHAL_SetHardwareType(context->hal, currentType);
    }

    g2d_printf("%s: fail with status %d\n", __FUNCTION__, status);
    return -1;
}

#if g2dENABLE_VG
static int g2d_blit_vg(void *handle, struct g2d_surface *src, struct g2d_surface *dst)
{
    gcsVG_RECT srcRect, dstRect;
    gceSTATUS  status    = gcvSTATUS_OK;
    struct g2dContext * context = gcvNULL;
    gctINT  srcWidth,srcHeight,dstWidth,dstHeight;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;
    gcoSURF src_surface = gcvNULL,dst_surface = gcvNULL;
    gceIMAGE_FILTER vg_blit_filter = gcvFILTER_POINT;
    gceVG_BLEND vg_blend_mode = gcvVG_BLEND_SRC;

    context = (struct g2dContext *)handle;

    if(src->rot != G2D_ROTATION_0 || dst->rot != G2D_ROTATION_0)
    {
        g2d_printf("%s: rotation is not supported by hardware vg, should enable G2D_HARDWARE_2D type \n", __FUNCTION__);
        return -1;
    }

    srcWidth = src->right - src->left;
    srcHeight = src->bottom - src->top;
    dstWidth = dst->right - dst->left;
    dstHeight = dst->bottom - dst->top;

    if(srcWidth != dstWidth || srcHeight != dstHeight)
    {
         vg_blit_filter = gcvFILTER_BI_LINEAR;
    }

    if(context->blending == gcvTRUE)
    {
       if((src->blendfunc & 0xf) == G2D_ONE && (dst->blendfunc & 0xf) == G2D_ZERO)
          vg_blend_mode = gcvVG_BLEND_SRC;
       else if((src->blendfunc & 0xf) == G2D_ONE && (dst->blendfunc & 0xf) == G2D_ONE_MINUS_SRC_ALPHA)
          vg_blend_mode = gcvVG_BLEND_SRC_OVER;
       else if((src->blendfunc & 0xf) == G2D_ONE_MINUS_DST_ALPHA && (dst->blendfunc & 0xf) == G2D_ONE)
          vg_blend_mode = gcvVG_BLEND_DST_OVER;
       else if((src->blendfunc & 0xf) == G2D_DST_ALPHA && (dst->blendfunc & 0xf) == G2D_ZERO)
          vg_blend_mode = gcvVG_BLEND_SRC_IN;
       else if((src->blendfunc & 0xf) == G2D_ZERO && (dst->blendfunc & 0xf) == G2D_SRC_ALPHA)
          vg_blend_mode = gcvVG_BLEND_DST_IN;
       else
       {
          g2d_printf("%s: blend mode(0x%x, 0x%x) is not supported by hardware vg, should enable hardware 2d.\n", __FUNCTION__, src->blendfunc, dst->blendfunc);
          return -1;
       }
    }

    /* Set current hardware type to VG. */
    if (context->separatedVG)
    {
       /* Query current hardware type. */
       gcoHAL_GetHardwareType(context->hal, &currentType);

       gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_VG);
    }

    gcmONERROR(
        g2d_construct_vg_surface(handle, &src_surface,
                src));

    gcmONERROR(
        g2d_construct_vg_surface(handle, &dst_surface,
                dst));

    gcmONERROR(
        gcoVG_SetTarget(
                context->engineVG, dst_surface, gcvORIENTATION_BOTTOM_TOP));

    gcmONERROR(
        gcoVG_EnableMask(
                context->engineVG, gcvFALSE));

    gcmONERROR(
        gcoVG_SetImageMode(
                context->engineVG, gcvVG_IMAGE_NORMAL));

    gcmONERROR(
        gcoVG_SetBlendMode(
                context->engineVG, vg_blend_mode));

    gcmONERROR(
        gcoVG_EnableScissor(
                context->engineVG, gcvFALSE));

    if(vg_blit_filter == gcvFILTER_POINT)
    {
        gcmONERROR(
            gcoVG_EnableColorTransform(
                    context->engineVG, gcvFALSE));
    }
    else
    {
        gctFLOAT ColorTransform[8];

        ColorTransform[0] = 0.995f;
        ColorTransform[1] = 0.995f;
        ColorTransform[2] = 0.995f;
        ColorTransform[3] = 1.0f;
        ColorTransform[4] = 0.001f;
        ColorTransform[5] = 0.001f;
        ColorTransform[6] = 0.001f;
        ColorTransform[7] = 0.0f;

        gcmONERROR(
            gcoVG_EnableColorTransform(
                    context->engineVG, gcvTRUE));

        gcmONERROR(
            gcoVG_SetColorTransform(
                    context->engineVG,ColorTransform));
    }

    srcRect.x = src->left;
    srcRect.y = src->top;
    srcRect.width = srcWidth;
    srcRect.height = srcHeight;

    dstRect.x = dst->left;
    dstRect.y = dst->top;
    dstRect.width = dstWidth;
    dstRect.height = dstHeight;

    gcmONERROR(
        gcoVG_DrawImageFilter(
                context->engineVG,
                src_surface,
                &srcRect,
                &dstRect,
                gcvFALSE,
                gcvFALSE,
                vg_blit_filter));

    gcoSURF_Unlock((gcoSURF) src_surface, gcvNULL);
    gcmONERROR(
        gcoSURF_Destroy((gcoSURF) src_surface));

    gcoSURF_Unlock((gcoSURF) dst_surface, gcvNULL);
    gcmONERROR(
        gcoSURF_Destroy((gcoSURF) dst_surface));

    if (context->separatedVG)
    {
        gcmVERIFY_OK(
            gcoHAL_SetHardwareType(gcvNULL, currentType));
    }

    return 0;

OnError:

    if (context->separatedVG)
    {
        gcoHAL_SetHardwareType(context->hal, currentType);
    }

    g2d_printf("%s: fail with status %d\n", __FUNCTION__, status);
    return -1;
}
#endif

int g2d_blit(void *handle, struct g2d_surface *src, struct g2d_surface *dst)
{
    struct g2d_surfaceEx srcEx, dstEx;
    srcEx.base = *src;
    dstEx.base = *dst;

    srcEx.tiling = G2D_LINEAR;
    dstEx.tiling = G2D_LINEAR;

    return g2d_blitEx(handle, &srcEx, &dstEx);
}

int g2d_blitEx(void *handle, struct g2d_surfaceEx *srcEx,
        struct g2d_surfaceEx *dstEx)
{
    gctINT  srcWidth,srcHeight,dstWidth,dstHeight;
    struct g2dContext * context = (struct g2dContext *)handle;

    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(!srcEx || !dstEx)
    {
        g2d_printf("%s: Invalid src and dst parameters!\n", __FUNCTION__);
        return -1;
    }

    struct g2d_surface *src = (struct g2d_surface *)srcEx;
    struct g2d_surface *dst = (struct g2d_surface *)dstEx;

    if(!context->blend_dim)
    {
        srcWidth = src->right - src->left;
        srcHeight = src->bottom - src->top;

        if(srcWidth <=0 || srcHeight <= 0 || srcWidth > src->width || srcHeight > src->height || src->width > src->stride)
        {
            g2d_printf("%s: Invalid src rect, left %d, top %d, right %d, bottom %d, width %d, height %d, stride %d!\n",
                       __FUNCTION__, src->left, src->top, src->right, src->bottom, src->width, src->height, src->stride);
            return -1;
        }

        if(!src->planes[0])
        {
            g2d_printf("%s: Invalid src planes[0] pointer=0x%" PRIx64 " !\n", __FUNCTION__, (uint64_t) src->planes[0]);
            return -1;
        }
    }
    else if(context->current_type != G2D_HARDWARE_2D)
    {
        g2d_printf("%s: blend dim is only supported by gpu 2d !\n", __FUNCTION__);
        return -1;
    }

    dstWidth = dst->right - dst->left;
    dstHeight = dst->bottom - dst->top;

    if(dstWidth <=0 || dstHeight <= 0 || dstWidth > dst->width || dstHeight > dst->height || dst->width > dst->stride)
    {
        g2d_printf("%s: Invalid dst rect, left %d, top %d, right %d, bottom %d, width %d, height %d, stride %d!\n",
                   __FUNCTION__, dst->left, dst->top, dst->right, dst->bottom, dst->width, dst->height, dst->stride);
        return -1;
    }

    if(!dst->planes[0])
    {
        g2d_printf("%s: Invalid dst planes[0] address=0x%" PRIx64 " !\n", __FUNCTION__, (uint64_t) dst->planes[0]);
        return -1;
    }

#if g2dENABLE_VG
    if(context->current_type == G2D_HARDWARE_VG)
    {
        if(((src->planes[0] - context->baseAddress2D) & 0x80000000)
          || ((dst->planes[0] - context->baseAddress2D) & 0x80000000))
        {
            //roll back to 2D when the address is mapped by 3D MMU
            g2d_make_current(handle, G2D_HARDWARE_2D);
        }
    }
#endif

#if ENABLE_OPENCL_CONVERSION
    enum opencl_usage tempusage;

    tempusage = GetOpenCLBlitUsage(srcEx, dstEx);

    if ((gcvTRUE == context->supportedCL) && (tempusage > OCL_USAGE_NOT_SUPPORTED))
    {
		if(context->sync_g2d)
        {
            g2d_finish(handle);
        }

        switch(tempusage)
        {
            case OCL_USAGE_NV12_TO_YUV420:
                context->sync_cl = 1;
                return g2d_opencl_conversion(context->ocl_context, &srcEx->base, &dstEx->base);
                break;

            case OCL_USAGE_RGBX8888_TO_RGB888:
                context->sync_cl = 1;
                return g2d_opencl_convert_rgbx8888_to_rgb888(context->ocl_context, &srcEx->base, &dstEx->base);
				break;

            case OCL_USAGE_NONRGBX8888_TO_RGB888:
            {
                struct g2d_surfaceEx *tmpSurfEx = NULL;
                struct g2d_buf *tmpBuf = NULL;

				if (GetTemporarySurface(context, &tmpSurfEx, &tmpBuf, dstEx->base.stride * dstEx->base.height * 4) != G2D_STATUS_OK) {
                    /* The error message is already issued in the GetTemporarySurface() call */
                    return G2D_STATUS_FAIL;
                }

                memcpy((void*)tmpSurfEx, (void*)dstEx, sizeof(struct g2d_surfaceEx));
                tmpSurfEx->base.planes[0] = tmpBuf->buf_paddr;
                tmpSurfEx->base.format = G2D_RGBX8888;

                /* First step, convert to RGBX_8888 format*/
                if(g2d_blitEx(handle, srcEx, tmpSurfEx) != G2D_STATUS_OK)
                {
                    return G2D_STATUS_FAIL;
                }

                context->flag_release_temp_buf = gcvFALSE;
                g2d_finish(handle);

                /* Second step, convert RGBX_8888 to RGB_888 */
				context->flag_release_temp_buf = gcvTRUE;
                context->sync_cl = 1;
                return g2d_opencl_convert_rgbx8888_to_rgb888(context->ocl_context, &tmpSurfEx->base, &dstEx->base);
                break;
            }

            case OCL_USAGE_YUYV_TO_YUV420:
            {
                struct g2d_surfaceEx *tmpSurfEx = NULL;
                struct g2d_buf *tmpUV = NULL;

                if (GetTemporarySurface(context, &tmpSurfEx, &tmpUV, dstEx->base.stride * dstEx->base.height) != G2D_STATUS_OK) {
                    /* The error message is already issued in the GetTemporarySurface() call */
                    return G2D_STATUS_FAIL;
                }

                memcpy((void*)tmpSurfEx, (void*)dstEx, sizeof(struct g2d_surfaceEx));
                tmpSurfEx->base.planes[1] = tmpUV->buf_paddr;
                tmpSurfEx->base.format = G2D_NV12;

                /* First step, convert to NV12 format*/
                if(g2d_blitEx(handle, srcEx, tmpSurfEx) != G2D_STATUS_OK)
                {
                    return G2D_STATUS_FAIL;
                }

                context->flag_release_temp_buf = gcvFALSE;
                g2d_finish(handle);

                /* Second step, convert NV12 to YUV420 */
                context->flag_release_temp_buf = gcvTRUE;
                context->sync_cl = 1;
                return g2d_opencl_conversion(context->ocl_context, &tmpSurfEx->base, &dstEx->base);
                break;
            }

            default:
                break;
        }
    }

    if (context->sync_cl)
    {
        g2d_finish(handle);
    }
#endif

    context->sync_g2d = 1;

    switch(context->current_type)
    {
    case G2D_HARDWARE_2D:
    default:
        return g2d_blit_2d(handle, srcEx, dstEx);
        break;
#if g2dENABLE_VG
    case G2D_HARDWARE_VG:
        return g2d_blit_vg(handle, src, dst);
        break;
#endif
    }

    return 0;
}

/*
* g2d_multi_blit
*/
static int g2d_multi_blit_2d(void *handle, struct g2d_surface_pair *sp[], int layers)
{
    gctINT i;
    gctUINT32 SourceMask[9] = {0x0, 0x1, 0x3, 0x7, 0xF, 0x1F, 0x3F, 0x7F, 0xFF};
    gctADDRESS physAddress;
    gctUINT32 srcBits, dstBits;
    gceSURF_ROTATION srcRot, dstRot;
    gctUINT32 Stride,uStride = 0,vStride = 0;
    gctUINT32 srcStride[3];
    gctUINT32 srcStrideNum = 1;
    gctADDRESS srcPlanes[3];
    gcsRECT srcRect, subRect;
    gceSTATUS  status    = gcvSTATUS_OK;
    struct g2dContext * context = gcvNULL;
    gceSURF_FORMAT srcFormat = gcvSURF_UNKNOWN;
    gceSURF_FORMAT dstFormat = gcvSURF_UNKNOWN;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;

    context = (struct g2dContext *)handle;
    //printf("context->current_type : %d\n", context->current_type);

    struct g2d_surface *src = gcvNULL;
    struct g2d_surface *dst = gcvNULL;

    /*-----------------------------*/
    /* init data for dst. */
    dst = &(sp[0]->d);

    switch(dst->format)
    {
    case G2D_RGB565:
        dstBits = 16;
        dstFormat = gcvSURF_R5G6B5;
        break;
    case G2D_RGBA8888:
        dstBits = 32;
        dstFormat = gcvSURF_A8B8G8R8;
        break;
    case G2D_RGBX8888:
        dstBits = 32;
        dstFormat = gcvSURF_X8B8G8R8;
        break;
    case G2D_BGRA8888:
        dstBits = 32;
        dstFormat = gcvSURF_A8R8G8B8;
        break;
    case G2D_BGRX8888:
        dstBits = 32;
        dstFormat = gcvSURF_X8R8G8B8;
        break;
    case G2D_BGR565:
        dstBits = 16;
        dstFormat = gcvSURF_B5G6R5;
        break;
    case G2D_ARGB8888:
        dstBits = 32;
        dstFormat = gcvSURF_B8G8R8A8;
        break;
    case G2D_ABGR8888:
        dstBits = 32;
        dstFormat = gcvSURF_R8G8B8A8;
        break;
    case G2D_XRGB8888:
        dstBits = 32;
        dstFormat = gcvSURF_B8G8R8X8;
        break;
    case G2D_XBGR8888:
        dstBits = 32;
        dstFormat = gcvSURF_R8G8B8X8;
        break;
    case G2D_RGBA5551:
        dstBits = 16;
        dstFormat = gcvSURF_A1B5G5R5;
        break;
    case G2D_RGBX5551:
        dstBits = 16;
        dstFormat = gcvSURF_X1B5G5R5;
        break;
    case G2D_BGRA5551:
        dstBits = 16;
        dstFormat = gcvSURF_A1R5G5B5;
        break;
    case G2D_BGRX5551:
        dstBits = 16;
        dstFormat = gcvSURF_X1R5G5B5;
        break;
    case G2D_YUYV:
        dstBits = 16;
        dstFormat = gcvSURF_YUY2;
        break;
    case G2D_UYVY:
        dstBits = 16;
        dstFormat = gcvSURF_UYVY;
        break;
    default:
        g2d_printf("%s, line%d: Invalid dst format %d!\n", __FUNCTION__, __LINE__, dst->format);
        return -1;
        break;
    }

    switch(dst->rot)
    {
    case G2D_ROTATION_0:
    default:
        /* for multi source blit, only set dstRot one time. */
        /* so set dstRot a default data */
        dstRot = gcvSURF_0_DEGREE;
        break;
    }

    /* for gcc warning "-Wunused-but-set-variable" */
    /*gcsRECT dstRect8[8];
    for(i = 0; i < layers; i++)
    {
        dstRect8[i].left   = sp[i]->d.left;
        dstRect8[i].top    = sp[i]->d.top;
        dstRect8[i].right  = sp[i]->d.right;
        dstRect8[i].bottom = sp[i]->d.bottom;
    }*/

    /* set alpha blending for dst. */

    /* Alpha blending mode. */
    gceSURF_PIXEL_ALPHA_MODE         dstAlphaMode = gcvSURF_PIXEL_ALPHA_STRAIGHT;

    /* Perpixel alpha premultiply. */
    gce2D_PIXEL_COLOR_MULTIPLY_MODE  dstPremultDstAlpha = gcv2D_COLOR_MULTIPLY_DISABLE;

    /* Global alpha blending mode. */
    gceSURF_GLOBAL_ALPHA_MODE        dstGlobalAlphaMode = gcvSURF_GLOBAL_ALPHA_OFF;

    /* Global alpha premultiply. */
    //gce2D_GLOBAL_COLOR_MULTIPLY_MODE dstPremultGlobalMode = gcv2D_GLOBAL_COLOR_MULTIPLY_DISABLE;

    /* Dest global alpha demultiply. */
    gce2D_PIXEL_COLOR_MULTIPLY_MODE  dstDemultDstAlpha = gcv2D_COLOR_MULTIPLY_DISABLE;

    /* Blend factor. */
    gceSURF_BLEND_FACTOR_MODE        dstFactorMode = gcvSURF_BLEND_ONE;

    /* Global alpha value. */
    gctUINT32                        dstGlobalAlpha = 0xFF000000;

    /* Get perpixelAlpha enabling state. */
    gctBOOL perpixelAlpha = _HasAlpha(dstFormat);

    if(context->blending)
    {
        switch(dst->blendfunc & 0xf)
        {
        case G2D_ZERO://Cd = Cd * 0
            dstFactorMode        = gcvSURF_BLEND_ZERO;
            break;
        case G2D_ONE://Cd = Cd * 1
            dstFactorMode        = gcvSURF_BLEND_ONE;
            if(perpixelAlpha && (dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
            {
                dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
            }
            break;
        case G2D_SRC_ALPHA://Cd = Cd * As
            dstFactorMode        = gcvSURF_BLEND_STRAIGHT;
            if(perpixelAlpha && (dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
            {
                dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
            }
            break;
        case G2D_ONE_MINUS_SRC_ALPHA://Cd = Cd * (1 - As)
            dstFactorMode        = gcvSURF_BLEND_INVERSED;
            if(perpixelAlpha && (dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
            {
                dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
            }
            break;
        case G2D_DST_ALPHA://Cd = Cd * Ad * 1
            dstFactorMode        = gcvSURF_BLEND_ONE;
            if(perpixelAlpha)
            {
                dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                dstAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
                if(dst->blendfunc & G2D_PRE_MULTIPLIED_ALPHA)
                {
                    g2d_printf("%s: G2D_PRE_MULTIPLIED_ALPHA should not be set with G2D_DST_ALPHA, ignored\n",
                        __FUNCTION__);
                }
            }
            break;
        case G2D_ONE_MINUS_DST_ALPHA://Cd = Cd * (1 - Ad) * 1
            dstFactorMode        = gcvSURF_BLEND_ONE;
            if(perpixelAlpha)
            {
                dstPremultDstAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                dstAlphaMode         = gcvSURF_PIXEL_ALPHA_INVERSED;
            }
            break;
        default:
            dstFactorMode        = gcvSURF_BLEND_ONE;
            break;
        }
    
        if(dst->blendfunc & G2D_DEMULTIPLY_OUT_ALPHA)
        {
            dstDemultDstAlpha = gcv2D_COLOR_MULTIPLY_ENABLE;
        }
    }

    
    /**/
    /* Set current hardware type to 2D. */
    if (context->separated2D)
    {
        /* Query current hardware type. */
        gcmONERROR(
            gcoHAL_GetHardwareType(context->hal, &currentType));
    
        gcmONERROR(
            gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_2D));
    }


    /*------------------------------------*/
    /* 1. Setup Target */
    /* 2. Setup Source */
    /* 3. Call multisource blit */
    /*-----------------------------------*/

    /* Setup Target */
    Stride = dst->stride * dstBits / 8;

    physAddress = dst->planes[0] - context->baseAddress2D;

    gcmONERROR(
        gco2D_SetGenericTarget(context->engine2D,
                                &physAddress, 1U,
                                &Stride, 1U,
                                gcvLINEAR,
                                dstFormat,
                                dstRot,
                                dst->width,
                                dst->height));

    /* Setup source */
    for(i = 0; i < layers; i++)
    {
        /* Setup source Index. */
        gcmONERROR(
            gco2D_SetCurrentSourceIndex(context->engine2D, i));

        /* Setup source physAddress */
        src = &(sp[i]->s);

        switch(src->format)
        {
        case G2D_RGB565:
            srcBits = 16;
            srcFormat = gcvSURF_R5G6B5;
            break;
        case G2D_RGBA8888:
            srcBits = 32;
            srcFormat = gcvSURF_A8B8G8R8;
            break;
        case G2D_RGBX8888:
            srcBits = 32;
            srcFormat = gcvSURF_X8B8G8R8;
            break;
        case G2D_BGRA8888:
            srcBits = 32;
            srcFormat = gcvSURF_A8R8G8B8;
            break;
        case G2D_BGRX8888:
            srcBits = 32;
            srcFormat = gcvSURF_X8R8G8B8;
            break;
        case G2D_BGR565:
            srcBits = 16;
            srcFormat = gcvSURF_B5G6R5;
            break;
        case G2D_ARGB8888:
            srcBits = 32;
            srcFormat = gcvSURF_B8G8R8A8;
            break;
        case G2D_ABGR8888:
            srcBits = 32;
            srcFormat = gcvSURF_R8G8B8A8;
            break;
        case G2D_XRGB8888:
            srcBits = 32;
            srcFormat = gcvSURF_B8G8R8X8;
            break;
        case G2D_XBGR8888:
            srcBits = 32;
            srcFormat = gcvSURF_R8G8B8X8;
            break;
        case G2D_RGBA5551:
            srcBits = 16;
            srcFormat = gcvSURF_A1B5G5R5;
            break;
        case G2D_RGBX5551:
            srcBits = 16;
            srcFormat = gcvSURF_X1B5G5R5;
            break;
        case G2D_BGRA5551:
            srcBits = 16;
            srcFormat = gcvSURF_A1R5G5B5;
            break;
        case G2D_BGRX5551:
            srcBits = 16;
            srcFormat = gcvSURF_X1R5G5B5;
            break;
        case G2D_YUYV:
            srcBits = 16;
            srcFormat = gcvSURF_YUY2;
            break;
        case G2D_YVYU:
            srcBits = 16;
            srcFormat = gcvSURF_YVYU;
            break;
        case G2D_UYVY:
            srcBits = 16;
            srcFormat = gcvSURF_UYVY;
            break;
        case G2D_VYUY:
            srcBits = 16;
            srcFormat = gcvSURF_VYUY;
            break;
        case G2D_NV16:
            srcBits = 8;
            srcFormat = gcvSURF_NV16;
            uStride = src->stride;
            srcStrideNum = 2;
            break;
        case G2D_I420:
            srcBits = 8;
            srcFormat = gcvSURF_I420;
            uStride = vStride = src->stride / 2;
            srcStrideNum = 3;
            break;
        default:
            g2d_printf("%s: Invalid src format %d!\n", __FUNCTION__, src->format);
            return -1;
            break;
        }

        switch(src->rot)
        {
        case G2D_ROTATION_0:
        default:
            srcRect.left = src->left;
            srcRect.top = src->top;
            srcRect.right = src->right;
            srcRect.bottom = src->bottom;
        
            srcRot = gcvSURF_0_DEGREE;
            break;
        case G2D_ROTATION_90:
            srcRect.left = src->top;
            srcRect.top = src->width - src->right;
            srcRect.right = src->bottom;
            srcRect.bottom = src->width - src->left;

            srcRot = gcvSURF_90_DEGREE;
            break;
        case G2D_ROTATION_180:
            srcRect.left = src->width - src->right;
            srcRect.top = src->height - src->bottom;
            srcRect.right = src->width - src->left;
            srcRect.bottom = src->height - src->top;

            srcRot = gcvSURF_180_DEGREE;
            break;
        case G2D_ROTATION_270:
            srcRect.left = src->height - src->bottom;
            srcRect.top = src->left;
            srcRect.right = src->height - src->top;
            srcRect.bottom = src->right;

            srcRot = gcvSURF_270_DEGREE;
            break;
        case G2D_FLIP_H:
            srcRect.left = src->width - src->right;
            srcRect.top = src->top;
            srcRect.right = src->width - src->left;
            srcRect.bottom = src->bottom;

            srcRot = gcvSURF_FLIP_X;
            break;
        case G2D_FLIP_V:
            srcRect.left = src->left;
            srcRect.top = src->height - src->bottom;
            srcRect.right = src->right;
            srcRect.bottom = src->height - src->top;

            srcRot = gcvSURF_FLIP_Y;
            break;
        }

        /* set alpha blending for each source. */
        if(context->blending)
        {
            /* Alpha blending mode. */
            gceSURF_PIXEL_ALPHA_MODE         srcAlphaMode = gcvSURF_PIXEL_ALPHA_STRAIGHT;

            /* Perpixel alpha premultiply. */
            gce2D_PIXEL_COLOR_MULTIPLY_MODE  srcPremultSrcAlpha = gcv2D_COLOR_MULTIPLY_DISABLE;

            /* Global alpha blending mode. */
            gceSURF_GLOBAL_ALPHA_MODE        srcGlobalAlphaMode = gcvSURF_GLOBAL_ALPHA_OFF;

            /* Global alpha premultiply. */
            gce2D_GLOBAL_COLOR_MULTIPLY_MODE srcPremultGlobalMode = gcv2D_GLOBAL_COLOR_MULTIPLY_DISABLE;

            /* Blend factor. */
            gceSURF_BLEND_FACTOR_MODE        srcFactorMode = gcvSURF_BLEND_ONE;

            /* Global alpha value. */
            gctUINT32                        srcGlobalAlpha = 0xFF000000;

            /* Get perpixelAlpha enabling state. */
            gctBOOL perpixelAlpha = _HasAlpha(srcFormat);

            switch(src->blendfunc & 0xf)
            {
            case G2D_ZERO://Cs = Cs * 0
                srcFactorMode        = gcvSURF_BLEND_ZERO;
                break;
            case G2D_ONE: //Cs = Cs * 1
                srcFactorMode        = gcvSURF_BLEND_ONE;
                if(perpixelAlpha && (src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
                {
                    srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                    srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
                }
                break;
            case G2D_SRC_ALPHA://Cs = Cs * As * 1
                srcFactorMode        = gcvSURF_BLEND_ONE;
                if(perpixelAlpha)
                {
                    srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                    srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
                    if(src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA)
                    {
                        g2d_printf("%s: G2D_PRE_MULTIPLIED_ALPHA should not be set with G2D_SRC_ALPHA, ignored\n",
                            __FUNCTION__);
                    }
                }
                break;
            case G2D_ONE_MINUS_SRC_ALPHA://Cs = Cs * (1 - As) * 1
                srcFactorMode        = gcvSURF_BLEND_ONE;
                if(perpixelAlpha)
                {
                    srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                    srcAlphaMode         = gcvSURF_PIXEL_ALPHA_INVERSED;
                }
                break;
            case G2D_DST_ALPHA://Cs = Cs * Ad
                srcFactorMode        = gcvSURF_BLEND_STRAIGHT;
                if(perpixelAlpha && (src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
                {
                    srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                    srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
                }
                break;
            case G2D_ONE_MINUS_DST_ALPHA://Cs = Cs * (1 - Ad)
                srcFactorMode        = gcvSURF_BLEND_INVERSED;
                if(perpixelAlpha && (src->blendfunc & G2D_PRE_MULTIPLIED_ALPHA))
                {
                    srcPremultSrcAlpha   = gcv2D_COLOR_MULTIPLY_ENABLE;
                    srcAlphaMode         = gcvSURF_PIXEL_ALPHA_STRAIGHT;
                }
                break;
            default:
                srcFactorMode        = gcvSURF_BLEND_ONE;
                break;
            }
            
            if(context->global_alpha_enable && src->global_alpha < 0xFF)
            {
                srcPremultGlobalMode = gcv2D_GLOBAL_COLOR_MULTIPLY_ALPHA;
                srcGlobalAlpha       = src->global_alpha << 24;

                if(perpixelAlpha)
                {
                    srcGlobalAlphaMode   = gcvSURF_GLOBAL_ALPHA_SCALE;
                }
                else
                {
                    srcGlobalAlphaMode   = gcvSURF_GLOBAL_ALPHA_ON;
                }
            }

            gcmONERROR(
                gco2D_EnableAlphaBlendAdvanced(context->engine2D,
                                                srcAlphaMode,
                                                dstAlphaMode,
                                                srcGlobalAlphaMode,
                                                dstGlobalAlphaMode,
                                                srcFactorMode,
                                                dstFactorMode));

            gcmONERROR(
                gco2D_SetPixelMultiplyModeAdvanced(context->engine2D,
                                                    srcPremultSrcAlpha,
                                                    dstPremultDstAlpha,
                                                    srcPremultGlobalMode,
                                                    dstDemultDstAlpha));
            gcmONERROR(
                gco2D_SetSourceGlobalColorAdvanced(context->engine2D,
                                                    srcGlobalAlpha));
        
            gcmONERROR(
                gco2D_SetTargetGlobalColorAdvanced(context->engine2D,
                                                    dstGlobalAlpha));
        }
        else
        {
            /* Disable alhpa blending. */
            gcmONERROR(
                gco2D_DisableAlphaBlend(context->engine2D));
        
            /* Disable premultiply. */
            gcmONERROR(
                gco2D_SetPixelMultiplyModeAdvanced(context->engine2D,
                                                    gcv2D_COLOR_MULTIPLY_DISABLE,
                                                    gcv2D_COLOR_MULTIPLY_DISABLE,
                                                    gcv2D_GLOBAL_COLOR_MULTIPLY_DISABLE,
                                                    gcv2D_COLOR_MULTIPLY_DISABLE));
        }

        
        /**/
        /*----*/
        //Stride = src->stride * srcBits / 8;
        //physAddress = src->planes[0] - context->baseAddress2D;
        switch(srcStrideNum)
        {
        case 3:
            srcPlanes[2] = src->planes[2] - context->baseAddress2D;
            srcStride[2] = vStride * srcBits / 8;
        case 2:
            srcPlanes[1] = src->planes[1] - context->baseAddress2D;
            srcStride[1] = uStride * srcBits / 8;
        case 1:
            srcPlanes[0] = src->planes[0] - context->baseAddress2D;
            srcStride[0] = src->stride * srcBits / 8;
            break;
        default:
            g2d_printf("%s, wrong srcStrideNum\n", __FUNCTION__);
            break;
        }


        gcmONERROR(
            gco2D_SetGenericSource(context->engine2D,
                                    &srcPlanes[0], srcStrideNum,
                                    &srcStride[0], srcStrideNum,
                                    gcvLINEAR,
                                    srcFormat,
                                    srcRot,
                                    src->width,
                                    src->height));
        
        /* Setup source Rect */
        gcmONERROR(gco2D_SetSource(context->engine2D, &srcRect));

        //gcmONERROR(gco2D_SetTargetRect(context->engine2D, &srcRect));

        /* Setup Clipping Rect */
        subRect.left = 0;
        subRect.top  = 0;
        subRect.right = dst->width;
        subRect.bottom = dst->height;
        gcmONERROR(gco2D_SetClipping(context->engine2D, &subRect));

        gcmONERROR(gco2D_SetROP(context->engine2D, 0xCC, 0xCC));
    }

    /* Do multissource blit. */
    gcmONERROR(gco2D_MultiSourceBlit(context->engine2D, SourceMask[layers], &subRect, 1U));

    //gcmONERROR(gco2D_MultiSourceBlit(context->engine2D, SourceMask[layers], gcvNULL, 0));

    /*---------------------------------------*/

    if (context->separated2D)
    {
        gcoHAL_SetHardwareType(context->hal, currentType);
    }
    context->clipping2D = gcvFALSE;

    return 0;

OnError:
    if (context->separated2D)
    {
        gcoHAL_SetHardwareType(context->hal, currentType);
    }

    g2d_printf("%s: fail with status %d\n", __FUNCTION__, status);
    return -1;
}

int g2d_multi_blit(void *handle, struct g2d_surface_pair *sp[], int layers)
{
    int i = 0;
    gctINT  srcWidth,srcHeight,dstWidth,dstHeight;
    struct g2d_surface *src = gcvNULL;
    struct g2d_surface *dst = gcvNULL;
    struct g2dContext * context = (struct g2dContext *)handle;

    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if(!sp || layers < 1 || layers > 8)
    {
        g2d_printf("%s: Invalid src and dst parameters!\n", __FUNCTION__);
        return -1;
    }

    if(!context->blend_dim)
    {
        for(i = 0; i < layers; i++)
        {
            src = &(sp[i]->s);
            srcWidth = src->right - src->left;
            srcHeight = src->bottom - src->top;

            if(srcWidth <=0 || srcHeight <= 0 || srcWidth > src->width || srcHeight > src->height || src->width > src->stride)
            {
                g2d_printf("%s: Invalid src rect, left %d, top %d, right %d, bottom %d, width %d, height %d, stride %d!\n",
                               __FUNCTION__, src->left, src->top, src->right, src->bottom, src->width, src->height, src->stride);
                return -1;
            }
        
            if(!src->planes[0])
            {
                g2d_printf("%s: Invalid src planes[0] pointer=0x%" PRIx64 " !\n", __FUNCTION__, (uint64_t)src->planes[0]);
                return -1;
            }
        }
    }
    else if(context->current_type != G2D_HARDWARE_2D)
    {
        g2d_printf("%s: blend dim is only supported by gpu 2d !\n", __FUNCTION__);
        return -1;
    }

    for(i = 0; i < layers; i++)
    {
        dst = &(sp[i]->d);
        dstWidth = dst->right - dst->left;
        dstHeight = dst->bottom - dst->top;
    
        if(dstWidth <=0 || dstHeight <= 0 || dstWidth > dst->width || dstHeight > dst->height || dst->width > dst->stride)
        {
            g2d_printf("%s: Invalid dst rect, left %d, top %d, right %d, bottom %d, width %d, height %d, stride %d!\n",
                        __FUNCTION__, dst->left, dst->top, dst->right, dst->bottom, dst->width, dst->height, dst->stride);
            return -1;
        }
        
        if(!dst->planes[0])
        {
            g2d_printf("%s: Invalid dst planes[0] address=0x%" PRIx64 " !\n", __FUNCTION__, (uint64_t) dst->planes[0]);
            return -1;
        }
    }

#if g2dENABLE_VG
    if(context->current_type == G2D_HARDWARE_VG)
    {
        /* TODO roll back to 2D when the address is mapped by 3D MMU*/
        src = &(sp[0]->s);
        dst = &(sp[0]->d);
        
        if(((src->planes[0] - context->baseAddress2D) & 0x80000000)
                || ((dst->planes[0] - context->baseAddress2D) & 0x80000000))
        {
            //roll back to 2D when the address is mapped by 3D MMU
            g2d_make_current(handle, G2D_HARDWARE_2D);
        }
    }
#endif

	context->sync_g2d = 1;

    switch(context->current_type)
    {
    case G2D_HARDWARE_2D:
    default:
        return g2d_multi_blit_2d(handle, sp, layers);
        break;
#if g2dENABLE_VG
    case G2D_HARDWARE_VG:
        //return g2d_multi_blit_vg(handle, sp, layers);
        break;
#endif
    }

    return 0;
}

int g2d_blit_dmabuf(void *handle, struct g2d_surface_dmabuf *src_dma, struct g2d_surface_dmabuf *dst_dma)
{
    g2d_printf("%s: g2d_blit_dmabuf is not supported on this hardware !\n", __FUNCTION__);
    return G2D_STATUS_NOT_SUPPORTED;
}

/**/
#define GC320_READ_STRIDE   512 //gc320 use tile mode instead of linear mode to read data
#define HW_COPY_THRESHOLD (32*32) //the experiential value from GB copybit sw/hw switch
int g2d_copy(void *handle, struct g2d_buf *d, struct g2d_buf* s, int size)
{
    int blit_size;
    int ret,width,height;
    struct g2d_surface src,dst;
    int dither=0, blending=0;
  //  struct g2d_buf_context *bufctx = NULL;

    if(!s->buf_vaddr || !d->buf_vaddr) return -1;

#ifdef GC320_READ_STRIDE
    if(size >= (int)(GC320_READ_STRIDE * PAGE_SIZE * 2))
    {
        width = GC320_READ_STRIDE;
    }
    else
    {
        width = GC320_READ_STRIDE >> 3;
    }

#else
    if(size >= (HW_COPY_THRESHOLD << 2)* PAGE_SIZE)
    {
        width = HW_COPY_THRESHOLD << 2;
    }
    else if(size >= HW_COPY_THRESHOLD * PAGE_SIZE)
    {
        width = HW_COPY_THRESHOLD;
    }
    else
    {
        width = HW_COPY_THRESHOLD >> 2;//RGBA pixel size is 4 bytes
    }
#endif

    height = size / (width * 4);
    if(height >= 16384) height = 16384;//gpu 2d limit for height

    blit_size = height * width * 4;

    if(!blit_size)
    {
         memcpy((void*)d->buf_vaddr, (void*)s->buf_vaddr, size);
         return 0;
    }

    src.planes[0] = s->buf_paddr;
    src.planes[1] = 0;
    src.planes[2] = 0;

    src.left = 0;
    src.top = 0;
    src.right = width;
    src.bottom = height;
    src.stride = width;
    src.width  = width;
    src.height = height;
    src.format = G2D_RGBA8888;
    src.rot    = G2D_ROTATION_0;

    dst.planes[0] = d->buf_paddr;
    dst.planes[1] = 0;
    dst.planes[2] = 0;

    dst.left = 0;
    dst.top = 0;
    dst.right = width;
    dst.bottom = height;
    dst.stride = width;
    dst.width  = width;
    dst.height = height;
    dst.format = G2D_RGBA8888;
    dst.rot    = G2D_ROTATION_0;

    g2d_query_cap(handle, G2D_DITHER, &dither);
    if(dither) g2d_disable(handle, G2D_DITHER);

    g2d_query_cap(handle, G2D_BLEND, &blending);
    if(blending) g2d_disable(handle, G2D_BLEND);

    ret = g2d_blit(handle, &src, &dst);

    if(dither) g2d_enable(handle, G2D_DITHER);
    if(blending) g2d_enable(handle, G2D_BLEND);

    if(ret) return ret;

    if(blit_size == size) return 0;

    if((size - blit_size) >= width * 4)
    {
        struct g2d_buf subd,subs;

        subd.buf_handle = d->buf_handle;
        subs.buf_size = d->buf_size - blit_size;
        subd.buf_paddr = d->buf_paddr + blit_size;
        subd.buf_vaddr = (void*)(gcmPTR2SIZE(d->buf_vaddr) + blit_size);

        subs.buf_handle = s->buf_handle;
        subs.buf_size = s->buf_size - blit_size;;
        subs.buf_paddr = s->buf_paddr + blit_size;
        subs.buf_vaddr = (void*)(gcmPTR2SIZE(s->buf_vaddr) + blit_size);

        return g2d_copy(handle, &subd, &subs, size - blit_size);
    }

    if (size > blit_size)
    {
        memcpy((void*)(gcmPTR2SIZE(d->buf_vaddr) + blit_size), (void*)(gcmPTR2SIZE(s->buf_vaddr) + blit_size), size - blit_size);
    }
#if 0 //disable below code since cache flush may require page-alignment, the better method is to invalidate destination buffer before copy
    //flush cache for the cacheable memory
    bufctx = (struct g2d_buf_context *)d->buf_handle;
    if(bufctx->cacheable)
    {
        struct g2d_buf temp;

        temp.buf_handle = d->buf_handle;
        temp.buf_vaddr  = (void*)(((int)d->buf_vaddr) + blit_size);
        temp.buf_paddr  = d->buf_paddr + blit_size;
        temp.buf_size   = d->buf_size - blit_size;

        g2d_cache_op(&temp, G2D_CACHE_FLUSH);
    }
#endif
    return 0;
}

int g2d_flush(void *handle)
{
    struct g2dContext * context = gcvNULL;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;

    context = (struct g2dContext *)handle;
    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    if (!context->sync_g2d)
    {
        return G2D_STATUS_OK;
    }

    /* Query current hardware type. */
    gcoHAL_GetHardwareType(context->hal, &currentType);

    switch(context->current_type)
    {
    case G2D_HARDWARE_2D:
    default:
        /* Set current hardware type to 2D. */
        if (context->separated2D)
        {
           gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_2D);
        }
        break;
#if g2dENABLE_VG
    case G2D_HARDWARE_VG:
         /* Set current hardware type to VG. */
        if (context->separatedVG)
        {
           gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_VG);
        }

        //gcoHAL_Flush is only used to flush VG pipeline
        gcmVERIFY_OK( gcoHAL_Flush(context->hal));

        break;
#endif
    }

    gcmVERIFY_OK(
          gcoHAL_Commit(context->hal, gcvFALSE));

    gcmVERIFY_OK(
          gcoHAL_SetHardwareType(gcvNULL, currentType));

    return 0;
}

int g2d_finish(void *handle)
{
    struct g2dContext * context = gcvNULL;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;

    context = (struct g2dContext *)handle;
    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

#if  ENABLE_OPENCL_CONVERSION
    if ((gcvTRUE == context->supportedCL) && context->sync_cl)
    {
        g2d_sync_opencl(context->ocl_context);
        context->sync_cl = 0;
        if(context->flag_release_temp_buf)
        {
            ReleaseTemporaryBuffs(context);
        }
    }
#endif

    if (!context->sync_g2d)
    {
        return G2D_STATUS_OK;
    }

    context->sync_g2d = 0;

    /* Query current hardware type. */
    gcoHAL_GetHardwareType(context->hal, &currentType);

    switch(context->current_type)
    {
    case G2D_HARDWARE_2D:
    default:
        /* Set current hardware type to 2D. */
        if (context->separated2D)
        {
           gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_2D);
        }
        break;
#if g2dENABLE_VG
    case G2D_HARDWARE_VG:
         /* Set current hardware type to VG. */
        if (context->separatedVG)
        {
           gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_VG);
        }

        //gcoHAL_Flush is only used to flush VG pipeline
        gcmVERIFY_OK( gcoHAL_Flush(context->hal));

        break;
#endif
    }

    gcmVERIFY_OK(
          gcoHAL_Commit(context->hal, gcvTRUE));

    gcmVERIFY_OK(
          gcoHAL_SetHardwareType(gcvNULL, currentType));

    return 0;
}

int g2d_close(void *handle)
{
    struct g2dContext * context = gcvNULL;

    context = (struct g2dContext *)handle;
    if(!context)
    {
        g2d_printf("%s: Invalid handle !\n", __FUNCTION__);
        return -1;
    }

    /* Destroy 2D engine. */
    gcmVERIFY_OK(
        gco2D_Destroy(context->engine2D));

    /* Destroy hal object. */
    gcmVERIFY_OK(
        gcoHAL_Destroy(context->hal));

    /* Destroy os object. */
    gcmVERIFY_OK(
        gcoOS_Destroy(context->os));

    /* TODO: Free allocated memory. */

#if ENABLE_OPENCL_CONVERSION
    if ((gcvTRUE == context->supportedCL) && context->ocl_context) {
        g2d_close_opencl(context->ocl_context);
        free(context->ocl_context);
        context->ocl_context = NULL;

        g2d_allocator_close();
    }
#endif
    /* Clean context. */
    free(context);

    return 0;
}

int g2d_cache_op(struct g2d_buf *buf, enum g2d_cache_mode op)
{
    gctSIZE_T Bytes = 0;
    gctPOINTER Logical = gcvNULL;
    gceSTATUS status = gcvSTATUS_OK;
    gcuVIDMEM_NODE_PTR Node = gcvNULL;
    struct g2d_buf_context *bufctx = NULL;

    if(!buf || !buf->buf_handle)
    {
        g2d_printf("%s: invalid buffer !\n", __FUNCTION__);
        return -1;
    }

    bufctx = (struct g2d_buf_context *)buf->buf_handle;

    Bytes = (gctSIZE_T)buf->buf_size;
    Logical = (gctPOINTER)buf->buf_vaddr;
    Node = (gcuVIDMEM_NODE_PTR)bufctx->handle;

    if(!Bytes || !Logical || !Node)
    {
        g2d_printf("%s: invalid buffer data!\n", __FUNCTION__);
        return -1;
    }

    switch(op)
    {
    case G2D_CACHE_CLEAN:
       gcmONERROR(gcoOS_CacheClean(gcvNULL, gcmPTR_TO_UINT64(Node), Logical, Bytes));
       break;
    case G2D_CACHE_FLUSH:
       gcmONERROR(gcoOS_CacheFlush(gcvNULL, gcmPTR_TO_UINT64(Node), Logical, Bytes));
       break;
    case G2D_CACHE_INVALIDATE:
       gcmONERROR(gcoOS_CacheInvalidate(gcvNULL, gcmPTR_TO_UINT64(Node), Logical, Bytes));
       break;
    default:
       break;
    }

    /* Success. */
    return 0;

OnError:

    g2d_printf("%s: fail with status %d", __FUNCTION__, status);

    /* Fail. */
    return -1;
}

struct g2d_buf * g2d_alloc(int size, int cacheable)
{
    gctSIZE_T Bytes = size;
    gctUINT32 physAddr = 0;
    struct g2d_buf *buf = NULL;
    gctPOINTER virtAddr = gcvNULL;
    gctPOINTER bufHandle= gcvNULL;
    gceSTATUS Status = gcvSTATUS_OK;
    struct g2d_buf_context *bufctx = NULL;

    Status = gcoOS_AllocateVideoMemory(gcvNULL, gcvTRUE, cacheable ? gcvTRUE : gcvFALSE, &Bytes, &physAddr, &virtAddr, &bufHandle);
    if(Status != gcvSTATUS_OK)
    {
        g2d_printf("%s: alloc memory fail with size %d!\n", __FUNCTION__, size);
        return  NULL;
    }

    buf = (struct g2d_buf *)malloc(sizeof(struct g2d_buf));
    if(!buf)
    {
        g2d_printf("%s: malloc g2d_buf fail !\n", __FUNCTION__);
        return NULL;
    }

    bufctx = (struct g2d_buf_context *)malloc(sizeof(struct g2d_buf_context));
    if(!bufctx)
    {
        g2d_printf("%s: malloc g2d_buf_context fail !\n", __FUNCTION__);
        free(buf); buf = NULL;
        return NULL;
    }

    bufctx->handle = (void*)bufHandle;
    bufctx->cacheable = cacheable;
    bufctx->physical = physAddr;

    buf->buf_handle = (void*)bufctx;
    buf->buf_vaddr = (void *)virtAddr;
    buf->buf_paddr = (g2d_phys_addr_t)physAddr;
    buf->buf_size = (int)Bytes;

    return buf;
}

int g2d_free(struct g2d_buf *buf)
{
    gceSTATUS Status = gcvSTATUS_OK;
    struct g2d_buf_context *bufctx = NULL;

    if(!buf)
    {
        g2d_printf("%s: invalid g2d_buf !\n", __FUNCTION__);
        return -1;
    }

    if(buf->buf_handle)
    {
        bufctx = (struct g2d_buf_context *)buf->buf_handle;

        Status = gcoOS_FreeVideoMemory(gcvNULL, (gctPOINTER)bufctx->handle);
        if(Status != gcvSTATUS_OK)
        {
            free(bufctx);
            free(buf);
            g2d_printf("%s: g2d_free fail !\n", __FUNCTION__);
            return -1;
        }
        free(bufctx);
    }

    free(buf);
    return 0;
}

int g2d_buf_export_fd(struct g2d_buf *buf)
{
    gceSTATUS status = gcvSTATUS_OK;
    gctINT32 fd = -1;

    if (!buf || !buf->buf_handle) {
        return -1;
    }

    struct g2d_buf_context *bufctx = buf->buf_handle;

    status = gcoHAL_ExportVideoMemory(gcmPTR_TO_UINT64(bufctx->handle),
                                        O_RDWR, &fd);
    if(status != gcvSTATUS_OK)
    {
        g2d_printf("export this buf fail! %d\n", status);
        return G2D_STATUS_FAIL;
    }

    return fd;
}

#ifdef LINUX
int g2d_create_fence_fd(void *handle)
{
    gceSTATUS status = gcvSTATUS_OK;
    gctSIGNAL signal;
    int fence_fd;
    gceHARDWARE_TYPE currentType = gcvHARDWARE_3D;
    struct g2dContext * context = (struct g2dContext *)handle;
    if(!context)
    {
        g2d_printf("%s: invalid handle !\n", __FUNCTION__);
        return -1;
    }

    /* Query current hardware type. */
    gcoHAL_GetHardwareType(context->hal, &currentType);

    /* Set current hardware type to 2D. */
    if (context->separated2D)
    {
       gcoHAL_SetHardwareType(context->hal, gcvHARDWARE_2D);
    }

    do
    {
        /* Create sync point. */
        status = gcoOS_CreateSignal(gcvNULL, gcvTRUE, &signal);

        if (gcmIS_ERROR(status))
        {
            gcmVERIFY_OK(gcoHAL_Commit(gcvNULL, gcvTRUE));
            break;
        }

        /* Create native fence. */
        status = gcoOS_CreateNativeFence(gcvNULL, signal, &fence_fd);

        if (gcmIS_ERROR(status))
        {
            gcmVERIFY_OK(gcoHAL_Commit(gcvNULL, gcvTRUE));
            break;
        }

        {
            gcsHAL_INTERFACE iface;

            /* Submit the sync point. */
            iface.command            = gcvHAL_SIGNAL;
            iface.engine             = gcvENGINE_RENDER;
            iface.u.Signal.signal    = gcmPTR_TO_UINT64(signal);
            iface.u.Signal.auxSignal = 0;
            iface.u.Signal.process   = gcmPTR_TO_UINT64(gcoOS_GetCurrentProcessID());
            iface.u.Signal.fromWhere = gcvKERNEL_PIXEL;

            /* Send event. */
            gcoHAL_ScheduleEvent(gcvNULL, &iface);
        }

        /* Commit commands. */
        gcoHAL_Commit(gcvNULL, gcvFALSE);

        /* Flush commands. */
        gcoHAL_FlushCommand(gcvNULL);

        /* Now destroy the sync point. */
        gcmVERIFY_OK(gcoOS_DestroySignal(gcvNULL, signal));
    }
    while (gcvFALSE);

    gcmVERIFY_OK(gcoHAL_SetHardwareType(gcvNULL, currentType));

    if (gcmIS_ERROR(status))
    {
        g2d_printf("%s: g2d_create_fence_fd fail !\n", __FUNCTION__);
        return -1;
    }

    return fence_fd;
}
#endif

int g2d_set_warp_coordinates(void *handle, struct g2d_warp_coordinates *coord)
{
    /* Not supported by GPU 2D */

    return -1;
}

#if ENABLE_OPENCL_CONVERSION
/*
 * g2d_allocator
 *
 */
#ifndef G2D_DEFAULT_CACHE_SIZE
#define G2D_DEFAULT_CACHE_SIZE (32 * 1024 * 1024)
#endif

struct g2dCacheBuf
{
    struct g2d_buf *bufPtr;    ///< g2d_buf or NULL if this entry is unoccupied.
    size_t size;                ///< size of g2d_buf if occupied.
    size_t lastUsed;            ///< last time buf was freed.
    bool inUse;                 ///< g2d_buf is in use, temporarily cannot be freed.
    bool preAlloc;              ///< g2d_buf was preallocated, permanently cannot be freed.
};

struct g2dCachePool
{
    struct g2dCacheBuf *pool;   ///< Array of pool entries.
    size_t count;               ///< Number of entries in pool.
    size_t preAllocCount;       ///< Number of preallocated entries in pool and index of first non-preallocated entry in pool.
    size_t maxSize;             ///< Maximum total size of g2d_bufs allocated.
    size_t highestSize;         ///< Largest size allocated so far
    pthread_mutex_t mutex;      ///< Mutex protecting access to cache pool.
    bool initDone;              ///< Whether initialization has been done.
};

static struct g2dCachePool g2d_buf_cache = {
	.mutex = PTHREAD_MUTEX_INITIALIZER,
};

struct g2d_allocator_options {
    /// Maximum g2d_buf cache size
    size_t max_cache_size;

    /// NULL, or pointer to size_t array ending with a 0 value
    size_t *preallocated_buffer_size_list;

    /// Cacheable allocator?
    int cacheable;
};

#if 0
#define CachePrintf(fmt, ...) do { g2d_printf(fmt, ##__VA_ARGS__); } while (0)
#else
#define CachePrintf(fmt, ...)
#endif

/**
 * This function gets a timestamp for cache LRU.
 * Nothing fancy is required here.  A simple counter will do.
 * @return monotonically increasing counter value.
 */
static uint64_t
CacheGetTimestamp(void)
{
    static uint64_t nextTimestamp;
    return ++nextTimestamp;
}

/**
 * g2dCacheBuf comparison function for qsort.
 * Sorts arguments in ascending lastUsed order.
 * @param a first g2dCacheBuf pointer
 * @param b second g2dCacheBuf pointer
 * @return -1, 0, or 1 according to order of arguments
 */
static int
CacheCompareFn(const void *const a, const void *const b)
{
    const struct g2dCacheBuf *const cba = a;
    const struct g2dCacheBuf *const cbb = b;
    if (cba->lastUsed < cbb->lastUsed) {
        return -1;
    } else if (cba->lastUsed > cbb->lastUsed) {
        return 1;
    } else {
        return 0;
    }
}

/**
 * Free unused g2d buffers until total size of all buffers is below
 * maximum cache size.  Preallocated buffers are never freed.
 */
static void
CacheShrinkPool(void)
{
    /* Measure current pool size */
    size_t totalSize = 0;
    for (size_t i = 0; i < g2d_buf_cache.count; ++i) {
        if (g2d_buf_cache.pool[i].bufPtr) {
            totalSize += g2d_buf_cache.pool[i].size;
        }
    }
    /* If the pool is bigger than the limit, find and remove non-inUse, non-preAlloc entries */
    if (totalSize > g2d_buf_cache.maxSize) {
        CachePrintf("totalSize = %zu, maxSize = %zu", totalSize, g2d_buf_cache.maxSize);
        /* Sort non-prealloc array by lastUsed ascending */
        qsort(g2d_buf_cache.pool + g2d_buf_cache.preAllocCount, g2d_buf_cache.count - g2d_buf_cache.preAllocCount, sizeof(struct g2dCacheBuf), CacheCompareFn);
        /* Remove oldest non-prealloc buffer */
        for (size_t i = g2d_buf_cache.preAllocCount; i < g2d_buf_cache.count; ++i) {
            /* No poolBuf here, move on */
            if (!g2d_buf_cache.pool[i].bufPtr) {
                continue;
            }
            /* poolBuf is in use, move on */
            if (g2d_buf_cache.pool[i].inUse) {
                continue;
            }
            /* we found a match, remove it */
            CachePrintf("erasing cached g2d_buf %p size %zu", g2d_buf_cache.pool[i].bufPtr, g2d_buf_cache.pool[i].size);
            g2d_free(g2d_buf_cache.pool[i].bufPtr);
            totalSize -= g2d_buf_cache.pool[i].size;
            g2d_buf_cache.pool[i] = (struct g2dCacheBuf) {
                .bufPtr = NULL,
                .size = 0,
            };
            /* exit loop now if we reduced space enough */
            if (totalSize <= g2d_buf_cache.maxSize) {
                break;
            }
        }
        CachePrintf("final totalSize = %zu, maxSize = %zu", totalSize, g2d_buf_cache.maxSize);
    }
#ifdef __QNXNTO__
    /* If this is the largest pool size ever, slog a message with the size.  Only QNX for now. */
    if (totalSize > g2d_buf_cache.highestSize) {
        g2d_printf("g2d_buf maximum cache size exceeded (%zu bytes)", totalSize);
        g2d_buf_cache.highestSize = totalSize;
    }
#endif
}

/**
 * Increase the size of the cache pool array until it contains at least
 * one free slot.
 * @return G2D_STATUS_OK if successful, G2D_STATUS_FAIL on memory
 * allocation failure.
 */
static int
CacheGrowPool(void)
{
    size_t new_count = g2d_buf_cache.count * 2;
    /* At least double the current size */
    if (new_count < 16) {
        new_count = 16;
    }
    CachePrintf("resizing bufsCache from %zu to %zu", g2d_buf_cache.count, new_count);
    struct g2dCacheBuf *const new_pool = realloc(g2d_buf_cache.pool, new_count * sizeof(struct g2dCacheBuf));
    if (!new_pool) {
        CachePrintf("failed to resize bufsCache from %zu to %zu", g2d_buf_cache.count, new_count);
        return G2D_STATUS_FAIL;
    }
    /* NULL-initialize remaining new pool entry spaces */
    for (struct g2dCacheBuf *p = new_pool + g2d_buf_cache.count; p < new_pool + new_count; ++p) {
        *p = (struct g2dCacheBuf) {
            .bufPtr = NULL,
        };
    }
    /* Update cache pool */
    g2d_buf_cache.pool = new_pool;
    g2d_buf_cache.count = new_count;
    return G2D_STATUS_OK;
}

/**
 * Create a new cache pool.
 */
static void
CacheNewPool(struct g2d_allocator_options *const opts)
{
    /* Do nothing if already initialized. */
    pthread_mutex_lock(&g2d_buf_cache.mutex);
    if (!g2d_buf_cache.initDone) {

	/* Get g2d_buf cache size limit */
	g2d_buf_cache.maxSize = opts->max_cache_size;

	/* Set g2d_buf cache preallocated buffers */
	if (opts->preallocated_buffer_size_list) {
	    for (size_t *bufSizePtr = opts->preallocated_buffer_size_list; *bufSizePtr; ++bufSizePtr) {
		const size_t new_size = *bufSizePtr;
		g2d_printf("preallocating g2d_buf size %g MiB (%zu bytes)", new_size / (1024 * 1024.0), new_size);

		/* Grow the pool if it is too small for the prealloc buffers */
		if (g2d_buf_cache.preAllocCount == g2d_buf_cache.count) {
		    /* Stop prealloc if we can't get the buffers */
		    if (CacheGrowPool() != G2D_STATUS_OK) {
			g2d_printf("could not grow cache pool, stopped preallocating g2d_bufs");
			break;
		    }
		}
		/* Allocate new g2d_buf */
		struct g2d_buf *buf = g2d_alloc(new_size, 0);
		if (!buf) {
		    g2d_printf("could not preallocate g2d_buf size %zu", new_size);
		    continue;
		}
		/* Insert a prealloc cache entry */
		g2d_printf("preallocated g2d_buf %p size %zu", buf, new_size);
		g2d_buf_cache.pool[g2d_buf_cache.preAllocCount] = (struct g2dCacheBuf) {
		    .bufPtr = buf,
		    .size = new_size,
		    .inUse = false,
		    .preAlloc = true,
		};
		++g2d_buf_cache.preAllocCount;
	    }
	}

	/* No "maximum cache size exceeded" until the maximum size is exceeded */
	g2d_buf_cache.highestSize = g2d_buf_cache.maxSize;
	g2d_buf_cache.initDone = true;
    }
    pthread_mutex_unlock(&g2d_buf_cache.mutex);
}

/**
 * Destroy the cache pool.  Must be called with g2d_allocator_mutex locked.
 *
 * Note the pool persists for the lifetime of the process.  It is shared by
 * all g2d contexts.  Thus the delete function is a no-op.
 */
static void
CacheDeletePool(void)
{
    CachePrintf("deleting cache pool intentionally does nothing");
}

/**
 * Allocate a g2d_buf of at least the requested size from the cache.
 * Creates a new g2d_buf if no suitable g2d_buf is already in the cache.
 * Caller must have locked g2d_cache_pool.mutex.
 * @param size Number of bytes to allocate in the g2d_buf.
 * @return Pointer to g2d_buf or NULL on error.
 */
static struct g2d_buf *
CacheGetPoolBufUnlocked(size_t const size)
{
    if (size > (size_t)INT_MAX) {
        g2d_printf("g2d_buf request with size %zu is too large", size);
        return NULL;
    }
    size_t bestIndex = g2d_buf_cache.count;
    size_t freeIndex = g2d_buf_cache.count;
    size_t totalUsed = 0;
    for (size_t i = 0; i < g2d_buf_cache.count; ++i) {
        totalUsed += g2d_buf_cache.pool[i].size;
        /* No poolBuf here, a free pool slot if we create a new buf */
        if (!g2d_buf_cache.pool[i].bufPtr) {
            freeIndex = i;
            continue;
        }
        /* poolBuf is in use, move on */
        if (g2d_buf_cache.pool[i].inUse) {
            continue;
        }
        /* poolBuf is too small to be useful, move on */
        if (g2d_buf_cache.pool[i].size < size) {
            continue;
        }
        /* Exact match for size, stop searching now */
        if (g2d_buf_cache.pool[i].size == size) {
            bestIndex = i;
            break;
        }
        /* No previous best match, remember this one and keep looking */
        if (bestIndex == g2d_buf_cache.count) {
            bestIndex = i;
            continue;
        }
        /* Better than previous best match, remember this one and keep looking */
        if (g2d_buf_cache.pool[bestIndex].size > g2d_buf_cache.pool[i].size) {
            bestIndex = i;
        }
    }

    /* Found a suitable cache entry, mark it in use and return */
    if (bestIndex < g2d_buf_cache.count) {
        CachePrintf("using g2d_buf %p size %zu for requested size %zu", g2d_buf_cache.pool[bestIndex].bufPtr, g2d_buf_cache.pool[bestIndex].size, size);
        g2d_buf_cache.pool[bestIndex].inUse = true;
        /* Make sure g2d_buf size matches request size */
        g2d_buf_cache.pool[bestIndex].bufPtr->buf_size = size;
        return g2d_buf_cache.pool[bestIndex].bufPtr;
    }

    /* No suitable cache entry, have to make a new one */
    CachePrintf("no cached buf for requested size %zu", size);

    /* No free slots in pool, resize array */
    if (freeIndex == g2d_buf_cache.count) {
        /* Stop alloc if we can't store the buffer anywhere */
        if (CacheGrowPool() != G2D_STATUS_OK) {
            return NULL;
        }
    }

    /* Create new pool buf, always uncached in g2d driver */
    struct g2d_buf *new_buf = g2d_alloc(size, 0);

    /* Failed to create new pool buf, don't need to undo pool resize */
    if (!new_buf) {
        g2d_printf("could not allocate new g2d_buf size %zu, total current pool size is %zu", size, totalUsed);
        return NULL;
    }

    /* New buf created, insert it into the cache at the free index we found or created */
    g2d_buf_cache.pool[freeIndex] = (struct g2dCacheBuf) {
        .bufPtr = new_buf,
        .size = size,
        .inUse = true,
    };

    /* Remove any excess pool entries */
    CacheShrinkPool();

    /* Return new buf */
    return new_buf;
}

/**
 * Obtain a g2d_buf from the cache.
 * @param size Minimum number of bytes in the returned g2d_buf.
 * @return g2d_buf containing at least the minimum number of bytes,
 * or NULL if no such buffer could be allocated.
 */
static struct g2d_buf *
CacheGetPoolBuf(size_t const size)
{
    pthread_mutex_lock(&g2d_buf_cache.mutex);
    struct g2d_buf *const rv = CacheGetPoolBufUnlocked(size);
    pthread_mutex_unlock(&g2d_buf_cache.mutex);
    return rv;
}

/**
 * Release a g2d_buf to the cache.
 * The g2d_buf must have been allocated by CacheGetPoolBuf.
 * @param buf g2d_buf to be released.
 */
static void
CachePutPoolBuf(struct g2d_buf *const buf)
{
    pthread_mutex_lock(&g2d_buf_cache.mutex);
    /* Find buf in the cache */
    struct g2dCacheBuf *foundBuf = NULL;
    for (size_t i = 0; i < g2d_buf_cache.count; ++i) {
        if (g2d_buf_cache.pool[i].bufPtr == buf) {
            CachePrintf("put g2d_buf %p", buf);
            foundBuf = &g2d_buf_cache.pool[i];
            break;
        }
    }
    /* buf not found.  Bug in the g2d code? */
    if (!foundBuf) {
        g2d_printf("attempted to put g2d_buf %p that is not in cache", buf);
        pthread_mutex_unlock(&g2d_buf_cache.mutex);
        return;
    }
    /* Buf must be in use to be put */
    if (!foundBuf->inUse) {
        g2d_printf("FATAL: attempted double-free on g2d_buf %p", buf);
        abort();
    }
    /* Restore g2d_buf size to original allocated size */
    buf->buf_size = foundBuf->size;
    /* Mark buf not in use */
    foundBuf->inUse = false;
    foundBuf->lastUsed = CacheGetTimestamp();
    /* Pool may now have excess allocations, trim it if possible */
    CacheShrinkPool();
    pthread_mutex_unlock(&g2d_buf_cache.mutex);
}

#if defined(LINUX) || defined(__QNX__)
static pthread_mutex_t g2d_allocator_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g2d_allocator_reference_counter=0;
#endif

static void g2d_allocator_init(void)
{
#if defined(LINUX) || defined(__QNX__)
    pthread_mutex_lock(&g2d_allocator_mutex);

    if (g2d_allocator_reference_counter++ >0) goto exit;
#endif

    struct g2d_allocator_options opts = {
        .cacheable = 0,
        .max_cache_size = G2D_DEFAULT_CACHE_SIZE,
        .preallocated_buffer_size_list = NULL,
    };

    CacheNewPool(&opts);

#if defined(LINUX) || defined(__QNX__)
exit:
    pthread_mutex_unlock(&g2d_allocator_mutex);
#endif
}

static void g2d_allocator_close(void)
{
#if defined(LINUX) || defined(__QNX__)
    pthread_mutex_lock(&g2d_allocator_mutex);

    if(--g2d_allocator_reference_counter > 0) goto exit;
#endif

    CacheDeletePool();

#if defined(LINUX) || defined(__QNX__)
exit:
    pthread_mutex_unlock(&g2d_allocator_mutex);
#endif
}

#endif
