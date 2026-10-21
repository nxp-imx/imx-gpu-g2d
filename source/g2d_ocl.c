/*
 * Copyright 2020-2022 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "g2d.h"
#include "g2dExt.h"
#include <CL/cl.h>
#include <CL/cl_ext.h>
#ifndef CL_MEM_USE_UNCACHED_HOST_MEMORY_VIV
#include <CL/cl_ext_viv.h>
#endif
#include "g2d_macros.h"
#if defined(LINUX) || defined(__QNX__)
#include <pthread.h>
#endif

#define CL_ERROR !CL_SUCCESS

struct opencl_context
{
    char *src;
    size_t size;

    cl_platform_id  platform_id;
    cl_device_id  device_id;
    cl_context  context;
    cl_command_queue cq;
    cl_program  program;
    cl_kernel  kernel_nv12_to_yuv420;
    cl_kernel  kernel_rgbx8888_to_rgb888;
};

int g2d_close_opencl(void *context);

static cl_int BuildProgram (cl_program *program, cl_device_id *device_id,
        cl_context context,  char *kernel_string);
static cl_int Init (cl_platform_id *platform_id, cl_device_id *device_id,
        cl_context *context, cl_command_queue *cq);
static int CreateKernel (cl_program program, cl_kernel *kernel,
        char *kernel_name);

char  g_tile2linear_kernel []=
"#pragma unroll 		\n"
"__kernel void convert_nv12_to_yuv420 (__global uchar *srcY,\n"
"                  __global uchar *srcUV,\n"
"                  __global uchar *dstY,\n"
"                  __global uchar *dstU,\n"
"                  __global uchar *dstV,\n"
"                  int srcStride,\n"
"                  int dstStride, int leftover)\n"
"{\n"
"   int x = get_global_id(0);\n"
"   int y = get_global_id(1);\n"
"\n"
"   if (srcY != dstY) { \n"
"   uchar16 y16 = vload16(x, srcY + 2 * y * srcStride + leftover);\n"
"   vstore16(y16, x, dstY + 2 * y * dstStride + leftover);\n"
"   uchar16 y16_line2 = vload16(x, srcY + (2 * y + 1) * srcStride + leftover);\n"
"   vstore16(y16_line2, x, dstY + (2 * y + 1)* dstStride + leftover);\n"
"   }\n"
"\n"
"   uchar16 uv16 = vload16(x, srcUV + y * srcStride + leftover);\n"
"   vstore8(uv16.s02468ace, x, dstU + y * dstStride / 2 + leftover / 2);\n"
"   vstore8(uv16.s13579bdf, x, dstV + y * dstStride / 2 + leftover / 2);\n"
"}\n"
"__kernel void convert_rgbx8888_to_rgb888 (__global uchar *srcRGBX8888,\n"
"                  __global uchar *dstRGB888)\n"
"{\n"
"   int x = get_global_id(0);\n"
"\n"
"   uchar4 rgbx = vload4(x, srcRGBX8888);\n"
"   vstore3(rgbx.xyz, x, dstRGB888);\n"
"}\n"
;

int g2d_init_opencl(void **context)
{
    cl_int ret;
    struct opencl_context *ocl_context = NULL;

    ocl_context = calloc(1, sizeof(struct opencl_context));
    if (!ocl_context)
    {
        g2d_printf("%s Failed to allocate opencl context\n",__FUNCTION__);
        return G2D_STATUS_FAIL;
    }

    //prepare opencl
    ret = Init (&ocl_context->platform_id, &ocl_context->device_id,
            &ocl_context->context, &ocl_context->cq);
    if (ret != CL_SUCCESS)
    {
        g2d_printf("%s Failed to initialize OpenCL\n",__FUNCTION__);
        goto exit;
    }

    ret = BuildProgram (&ocl_context->program, &ocl_context->device_id,
            ocl_context->context, g_tile2linear_kernel);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s Failed to build kernel\n",__FUNCTION__);
        goto exit;
    }

    if(CreateKernel (ocl_context->program, &ocl_context->kernel_nv12_to_yuv420,
                (char *) "convert_nv12_to_yuv420"))
    {
        g2d_printf ("%s Failed to create kernel_nv12_to_yuv420\n",__FUNCTION__);
        goto exit;
    }
    if(CreateKernel (ocl_context->program, &ocl_context->kernel_rgbx8888_to_rgb888,
                (char *) "convert_rgbx8888_to_rgb888"))
    {
        g2d_printf ("%s Failed to create kernel_rgbx8888_to_rgb888\n",__FUNCTION__);
        goto exit;
    }

    *context = ocl_context;

    return G2D_STATUS_OK;

exit:
    g2d_close_opencl(ocl_context);
    if (ocl_context) {
        free(ocl_context);
        ocl_context = NULL;
    }

    return G2D_STATUS_FAIL;
}

int g2d_opencl_conversion(void *context, struct g2d_surface *src,
        struct g2d_surface *dst)
{
    int status = G2D_STATUS_OK;
    unsigned int  nPicHeight, srcStride, dstStride;
    int sizeSrcY, sizeDstY;
    size_t global2d[2];
    size_t local2d [2];
    size_t offset2d[2];
    int leftover = 0;
    cl_int ret;
    cl_mem_flags viv_phys_flags = CL_MEM_USE_HOST_PHYSICAL_ADDR_VIV
                                | CL_MEM_USE_UNCACHED_HOST_MEMORY_VIV;
    void *data;

    cl_mem memSrcY = NULL;
    cl_mem memSrcUV= NULL;
    cl_mem memDstY = NULL;
    cl_mem memDstU = NULL;
    cl_mem memDstV = NULL;
    cl_kernel g2d_opencl_kernel = NULL;

    struct opencl_context *ocl_context = (struct opencl_context *)context;

    if (!ocl_context)
    {
        g2d_printf ("%s invalid opencl context line:%d\n",
                __FUNCTION__, __LINE__);
        return G2D_STATUS_FAIL;
    }

    nPicHeight= dst->height;
    dstStride = dst->stride;
    srcStride = src->stride;

    sizeSrcY = srcStride * nPicHeight;
    sizeDstY = dstStride * nPicHeight;

    data = (void*)(unsigned long)(unsigned int)src->planes[0];
    memSrcY = clCreateBuffer (ocl_context->context,
            viv_phys_flags |  CL_MEM_READ_ONLY, sizeSrcY, data, &ret);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s Failed to Allocate memSrcY buffer\n",__FUNCTION__);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

    if (src->format != G2D_YUYV)
    {
        data = (void*)(unsigned long)(unsigned int)src->planes[1];
        memSrcUV = clCreateBuffer (ocl_context->context,
                viv_phys_flags  | CL_MEM_READ_ONLY, sizeSrcY/2, data, &ret);
        if (ret != CL_SUCCESS)
        {
            g2d_printf ("%s Failed to Allocate memSrcUV buffer\n",__FUNCTION__);
            status = G2D_STATUS_FAIL;
            goto exit;
        }
    }


    data = (void*)(unsigned long)(unsigned int)dst->planes[0];
    memDstY = clCreateBuffer (ocl_context->context,
            viv_phys_flags | CL_MEM_READ_WRITE, sizeDstY , data, &ret);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s Failed to Allocate DstY buffer\n", __FUNCTION__);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

    data = (void*)(unsigned long)(unsigned int)dst->planes[1];
    memDstU =clCreateBuffer (ocl_context->context,
            viv_phys_flags | CL_MEM_READ_WRITE, sizeDstY/4, data, &ret);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s Failed to Allocate DstU buffer\n", __FUNCTION__);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

    data = (void*)(unsigned long)(unsigned int)dst->planes[2];
    memDstV = clCreateBuffer (ocl_context->context,
            viv_phys_flags | CL_MEM_READ_WRITE, sizeDstY/4, data, &ret);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s Failed to Allocate DstV buffer\n", __FUNCTION__);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

    if ((G2D_NV12 == src->format) && (G2D_I420 == dst->format))
    {
        g2d_opencl_kernel = ocl_context->kernel_nv12_to_yuv420;
    }

    ret = clSetKernelArg(g2d_opencl_kernel, 0, sizeof(cl_mem), &memSrcY);
    ret |= clSetKernelArg(g2d_opencl_kernel, 1, sizeof(cl_mem), &memSrcUV);
    ret |= clSetKernelArg(g2d_opencl_kernel, 2, sizeof(cl_mem), &memDstY);
    ret |= clSetKernelArg(g2d_opencl_kernel, 3, sizeof(cl_mem), &memDstU);
    ret |= clSetKernelArg(g2d_opencl_kernel, 4, sizeof(cl_mem), &memDstV);
    ret |= clSetKernelArg(g2d_opencl_kernel, 5, sizeof(int), &srcStride);
    ret |= clSetKernelArg(g2d_opencl_kernel, 6, sizeof(int), &dstStride);
    ret |= clSetKernelArg(g2d_opencl_kernel, 7, sizeof(int), &leftover);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s clSetKernelArg fail %d\n",__FUNCTION__, ret);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

#define PLAT_VLOAD_BYTES 16
#define PLAT_LOCAL_SIZE  8
    global2d[0] = srcStride/PLAT_VLOAD_BYTES/PLAT_LOCAL_SIZE*PLAT_LOCAL_SIZE;
    global2d[1] = nPicHeight/2;
    local2d [0] = PLAT_LOCAL_SIZE;
    local2d [1] = 1;
    ret = clEnqueueNDRangeKernel(ocl_context->cq, g2d_opencl_kernel,
            2, NULL, global2d, local2d, 0, NULL, NULL);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s clEnqueueNDRangeKernel fail %d\n",__FUNCTION__, ret);
        status = G2D_STATUS_FAIL;
        goto exit;
    }
    leftover = srcStride - global2d[0] * PLAT_VLOAD_BYTES;
    if (0 != leftover) {
        leftover = leftover - PLAT_VLOAD_BYTES*PLAT_LOCAL_SIZE;
        offset2d[0] = global2d[0] - PLAT_LOCAL_SIZE;
        offset2d[1] = 0;
        local2d [0] = 1;
        local2d [1] = 1;
        ret = clSetKernelArg(g2d_opencl_kernel, 7, sizeof(int), &leftover);
        ret |= clEnqueueNDRangeKernel(ocl_context->cq, g2d_opencl_kernel,
                2, offset2d, global2d, local2d, 0, NULL, NULL);
        if (ret != CL_SUCCESS)
        {
            g2d_printf("%s NDRangeKernel fail %d, offset2d[]= %zd, %zd,"
                    " global2d[]= %zd, %zd, local2d[]=%zd %zd\n",
                    __FUNCTION__, ret, offset2d[0], offset2d[1],
                    global2d[0], global2d[1], local2d[0], local2d[1]);
            status = G2D_STATUS_FAIL;
            goto exit;
        }
    }

    clFlush (ocl_context->cq);

exit:
    if (memSrcY)
        clReleaseMemObject (memSrcY);

    if (memSrcUV)
        clReleaseMemObject (memSrcUV);

    if (memDstY)
        clReleaseMemObject (memDstY);

    if (memDstU)
        clReleaseMemObject (memDstU);

    if (memDstV)
        clReleaseMemObject (memDstV);

    return status;
}

int g2d_opencl_convert_rgbx8888_to_rgb888(void *context, struct g2d_surface *src,
        struct g2d_surface *dst)
{
    int status = G2D_STATUS_OK;
    unsigned int  nPicHeight, stride;
    int sizeSrc, sizeDst;
	size_t globalsize;
	size_t localsize;
    cl_int ret;
    cl_mem_flags viv_phys_flags = CL_MEM_USE_HOST_PHYSICAL_ADDR_VIV
                                | CL_MEM_USE_UNCACHED_HOST_MEMORY_VIV;
    void *data;

    cl_mem memSrcRGBX = NULL;
    cl_mem memDstRGB  = NULL;
    cl_kernel g2d_opencl_kernel = NULL;

    struct opencl_context *ocl_context = (struct opencl_context *)context;

    if (!ocl_context)
    {
        g2d_printf ("%s invalid opencl context line:%d\n",
                __FUNCTION__, __LINE__);
        return G2D_STATUS_FAIL;
    }

    nPicHeight= dst->height;
    stride = src->stride;

    sizeSrc = stride * nPicHeight * 4;
    sizeDst = stride * nPicHeight * 3;

    data = (void*)(unsigned long)(unsigned int)src->planes[0];
    memSrcRGBX = clCreateBuffer (ocl_context->context,
            viv_phys_flags |  CL_MEM_READ_ONLY, sizeSrc, data, &ret);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s Failed to Allocate memSrcY buffer\n",__FUNCTION__);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

    data = (void*)(unsigned long)(unsigned int)dst->planes[0];
    memDstRGB = clCreateBuffer (ocl_context->context,
            viv_phys_flags | CL_MEM_READ_WRITE, sizeDst , data, &ret);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s Failed to Allocate DstY buffer\n", __FUNCTION__);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

    g2d_opencl_kernel = ocl_context->kernel_rgbx8888_to_rgb888;

    ret = clSetKernelArg(g2d_opencl_kernel, 0, sizeof(cl_mem), &memSrcRGBX);
    ret |= clSetKernelArg(g2d_opencl_kernel, 1, sizeof(cl_mem), &memDstRGB);
    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s clSetKernelArg fail %d\n",__FUNCTION__, ret);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

#ifndef PLAT_LOCAL_SIZE
#define PLAT_LOCAL_SIZE  8
#endif
    globalsize = stride*nPicHeight;
	localsize = PLAT_LOCAL_SIZE;

    ret = clEnqueueNDRangeKernel(ocl_context->cq, g2d_opencl_kernel,
            1, NULL, &globalsize, &localsize, 0, NULL, NULL);

    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s clEnqueueNDRangeKernel fail %d\n",__FUNCTION__, ret);
        status = G2D_STATUS_FAIL;
        goto exit;
    }

    clFlush (ocl_context->cq);

exit:
    if (memSrcRGBX)
        clReleaseMemObject (memSrcRGBX);

    if (memDstRGB)
        clReleaseMemObject (memDstRGB);

    return status;
}

int g2d_sync_opencl(void *context)
{
    struct opencl_context *ocl_context = (struct opencl_context *)context;

    if (!ocl_context)
    {
        g2d_printf ("%s invalid opencl context line:%d\n",
                __FUNCTION__, __LINE__);
        return G2D_STATUS_FAIL;
    }

    clFinish (ocl_context->cq);

    return G2D_STATUS_OK;
}

int g2d_close_opencl(void *context)
{
    struct opencl_context *ocl_context = (struct opencl_context *)context;

    if (!ocl_context)
    {
        g2d_printf ("%s invalid opencl context line:%d\n",
                __FUNCTION__, __LINE__);
        return G2D_STATUS_FAIL;
    }

    if (ocl_context->cq) 
        clFinish (ocl_context->cq);

    if (ocl_context->kernel_nv12_to_yuv420) {
        clReleaseKernel (ocl_context->kernel_nv12_to_yuv420);
        ocl_context->kernel_nv12_to_yuv420 = NULL;
    }

    if (ocl_context->kernel_rgbx8888_to_rgb888) {
        clReleaseKernel (ocl_context->kernel_rgbx8888_to_rgb888);
        ocl_context->kernel_rgbx8888_to_rgb888 = NULL;
    }

    if (ocl_context->program) {
        clReleaseProgram(ocl_context->program);
        ocl_context->program = NULL;
    }

    if (ocl_context->cq) {
        clReleaseCommandQueue(ocl_context->cq);
        ocl_context->cq = NULL;
    }

    if (ocl_context->context) {
        clReleaseContext(ocl_context->context);
        ocl_context->context = NULL;
    }

    return G2D_STATUS_OK;
}

static cl_int Init (cl_platform_id *platform_id, cl_device_id *device_id,
        cl_context *context, cl_command_queue *cq)
{
    cl_uint  platforms, devices;
    cl_int error;

    error = clGetPlatformIDs (1, platform_id, &platforms);
    if (error != CL_SUCCESS)
        return CL_ERROR;

    error = clGetDeviceIDs ((* platform_id), CL_DEVICE_TYPE_GPU,
                        1, device_id, &devices);
    if (error != CL_SUCCESS)
        return CL_ERROR;

    cl_context_properties properties[] = {CL_CONTEXT_PLATFORM,
                                (cl_context_properties)(* platform_id), 0};

    (* context) = clCreateContext (properties, 1, device_id,
                                    NULL, NULL, &error);

    if (error != CL_SUCCESS)
        return CL_ERROR;

    (* cq) = clCreateCommandQueue ((* context), (* device_id), 0, &error);
    if (error != CL_SUCCESS)
        return CL_ERROR;

    return CL_SUCCESS;
}

static unsigned char *read_bin(const char *src_file_name, size_t *pu4_length)
{

    FILE *fp;
    int err;
    static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    static int size;
    static unsigned char *src = NULL;

    pthread_mutex_lock(&mutex);
    if(NULL != src)
    {
        *pu4_length = size;
        pthread_mutex_unlock(&mutex);
        return src;
    }

    fp = fopen(src_file_name, "rb");
    if(fp == NULL)
    {
        printf("No g2d kernel cache file %s\n", src_file_name);
        goto OnError;
    }

    err = fseek(fp, 0, SEEK_END);
    if(err != 0)
    {
        printf("Error seeking to end of file\n");
        goto OnError;
    }

    size = ftell(fp);
    if(size < 0)
    {
        printf("Error getting file position\n");
        goto OnError;
    }

    err = fseek(fp, 0, SEEK_SET);
    if(err != 0)
    {
        printf("Error seeking to start of file\n");
        goto OnError;
    }

    src = (unsigned char *)malloc(size);
    if(src == NULL)
    {
        printf("Error allocating %d bytes for the program source\n", size+1);
        goto OnError;
    }

    err = fread(src, 1, size, fp);
    if(err != size)
    {
        printf("only read %d bytes\n", err);
        free(src);
        src = NULL;
        goto OnError;
    }
    *pu4_length = size;
    fclose(fp);
    pthread_mutex_unlock(&mutex);

    return src;

OnError:
    if(NULL != fp)
    {
        fclose(fp);
    }
    pthread_mutex_unlock(&mutex);

    return NULL;
}

static cl_int BuildProgram (cl_program *program, cl_device_id *device_id,
        cl_context context, char *kernel_string)
{
    cl_int error = CL_SUCCESS;
    size_t size = strlen(kernel_string);
    unsigned char *source_binary;
    size_t length_binary;
    cl_int binary_status;
    FILE *fp_binary;
#if defined(ANDROID)
    const char *fullFileName = "/data/vendor/.opencl-g2d-bin/g2d_opencl_kernel.bin";
#else
    const char *fullFileName = "/tmp/g2d_opencl_kernel.bin";
#endif

    source_binary = read_bin(fullFileName, &length_binary);
    if(NULL == source_binary)
    {
        printf("Building g2d kernel ... ");
        (* program) = clCreateProgramWithSource (context,
                            1, (const char **)&kernel_string, &size, &error);
        if (error != CL_SUCCESS)
        {
            g2d_printf ("%s  error %d createProgramWithSource failed %8s",
                    __FUNCTION__, error, kernel_string);
            return CL_ERROR;
        }
    }
    else
    {
        (* program) = clCreateProgramWithBinary (context, 1, device_id,
                            &length_binary, (const unsigned char **)&source_binary,
                            &binary_status, &error);

        if (error != CL_SUCCESS)
        {
            g2d_printf ("%s  error %d createProgramWithBinary failed ",
                    __FUNCTION__, error);
            return CL_ERROR;
        }
    }

    error = clBuildProgram ((* program), 1, device_id, "", NULL, NULL);
    if (error < 0)
    {
        clGetProgramBuildInfo((* program), (* device_id),
                CL_PROGRAM_BUILD_LOG, size, kernel_string, NULL);
        g2d_printf ("%s  Failed  error %d \n %8s \n  ",
                __FUNCTION__, error, kernel_string);
        return error;
    }

    /* if no kernel bianry file, store it*/
    if(NULL == source_binary)
    {
        char *build_binary;
        size_t build_binary_size = 0;
        size_t returned_binary_size = 0;

        error = clGetProgramInfo((* program),
                                  CL_PROGRAM_BINARY_SIZES,
                                  sizeof(size_t),
                                  &build_binary_size,
                                  NULL);
        if(error != CL_SUCCESS)
        {
            printf("clGetProgramInfo failed\n");
            return CL_ERROR;
        }

        printf("buildBinarySize = %zu\n", build_binary_size);

        build_binary = (char*)malloc(build_binary_size);
        if(build_binary == NULL)
        {
            perror("malloc");
            return CL_ERROR;
        }

        error = clGetProgramInfo((* program),
                                  CL_PROGRAM_BINARIES,
                                  build_binary_size,
                                  &build_binary,
                                  &returned_binary_size);

        if(error != CL_SUCCESS)
        {
            printf("clGetProgramInfo failed\n");
            free(build_binary);
            return CL_ERROR;
        }

        fp_binary = fopen(fullFileName, "wb");
        if(fp_binary != NULL)
        {
            fwrite(build_binary, 1, build_binary_size, fp_binary);
            fclose(fp_binary);
        }
        else
        {
            printf("file open FAILED\n");
        }

        free(build_binary);
    }

    return error;
}

static int CreateKernel (cl_program program, cl_kernel *kernel,
        char *kernel_name)
{
    cl_int ret;
    *kernel = clCreateKernel (program, kernel_name, &ret);

    if (ret != CL_SUCCESS)
    {
        g2d_printf ("%s failed to create %s:  %d\n",
                __FUNCTION__, kernel_name,  ret);
        return -1;
    }
    return 0;
}
