/*
 * Copyright 2021 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <errno.h>
#include <linux/dma-buf.h>
#include <linux/version.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "g2dExt.h"
#include "g2d_macros.h"
#include "gc_hal.h"

#if LINUX_VERSION_CODE < KERNEL_VERSION(4, 14, 0)
#include <linux/ion.h>

const char *dev_ion = "/dev/ion";

static int g2d_ion_phys_dma(int fd, int dmafd, gctUINT32 *paddr, size_t *size) {
    int ret;
    struct ion_phys_dma_data data = {
        .phys = 0,
        .size = 0,
        .dmafd = dmafd,
    };

    struct ion_custom_data custom = {
        .cmd = ION_IOC_PHYS_DMA,
        .arg = (uintptr_t)&data,
    };

    ret = ioctl(fd, ION_IOC_CUSTOM, &custom);
    if (ret < 0) {
        g2d_printf("%s: ioctl ION_IOC_CUSTOM failed: %s\n", __FUNCTION__,
                   strerror(errno));
        return ret;
    }

    *paddr = data.phys;
    *size = data.size;

    return 0;
}

struct g2d_buf *g2d_buf_from_virt_addr(void *vaddr, int size) {
    int ret;
    int fd;

    if (!vaddr)
        return NULL;

    fd = open(dev_ion, O_RDWR);
    if (fd < 0) {
        g2d_printf("%s: open %s failed, %s\n", __FUNCTION__, dev_ion,
                   strerror(errno));
        return NULL;
    }

    struct ion_phys_virt_data data = {
        .virt = (unsigned long)vaddr,
        .phys = 0,
        .size = size,
    };

    struct ion_custom_data custom = {
        .cmd = ION_IOC_PHYS_VIRT,
        .arg = (uintptr_t)&data,
    };

    ret = ioctl(fd, ION_IOC_CUSTOM, &custom);
    close(fd);
    if (ret < 0) {
        g2d_printf("%s: ioctl ION_IOC_CUSTOM failed: %s\n", __FUNCTION__,
                   strerror(errno));
        return NULL;
    }

    struct g2d_buf *buf = (struct g2d_buf *)calloc(1, sizeof(struct g2d_buf));
    if (!buf) {
        g2d_printf("%s: calloc g2d_buf failed\n", __FUNCTION__);
        return NULL;
    }

    buf->buf_paddr = data.phys;
    buf->buf_vaddr = vaddr;
    buf->buf_size = data.size;
    buf->buf_handle = NULL;

    return buf;
}
#else
static int g2d_ion_phys_dma(int fd, int dmafd, gctUINT32 *paddr, size_t *size) {
    int ret = 0;
    struct dma_buf_phys query;

    ret = ioctl(dmafd, DMA_BUF_IOCTL_PHYS, &query);
    if (ret < 0) {
        g2d_printf("%s: ioctl DMA_BUF_IOCTL_PHYS failed: %s\n", __FUNCTION__,
                   strerror(errno));
        return ret;
    }
    *paddr = query.phys;

    return 0;
}

struct g2d_buf *g2d_buf_from_virt_addr(void *vaddr, int size) {
    g2d_printf("%s: NOT SUPPORTED\n", __FUNCTION__);
    return NULL;
}
#endif

struct g2d_buf *g2d_buf_from_fd(int fd) {
    gctUINT32 physAddr = 0;
    size_t size = 0;
    struct g2d_buf *buf = NULL;

    int ret;
    int ion_fd = 0;
#if LINUX_VERSION_CODE < KERNEL_VERSION(4, 14, 0)
    ion_fd = open(dev_ion, O_RDWR);
    if (ion_fd < 0) {
        g2d_printf("%s: open %s failed, %s\n", __FUNCTION__, dev_ion,
                   strerror(errno));
        return NULL;
    }
#endif

    ret = g2d_ion_phys_dma(ion_fd, fd, &physAddr, &size);

#if LINUX_VERSION_CODE < KERNEL_VERSION(4, 14, 0)
    close(ion_fd);
#endif

    if (ret < 0) {
        g2d_printf("%s: get phys address failed\n", __FUNCTION__);
        return NULL;
    }

    /* Construct g2d_buf */
    buf = (struct g2d_buf *)calloc(1, sizeof(struct g2d_buf));
    if (!buf) {
        g2d_printf("%s: calloc g2d_buf failed\n", __FUNCTION__);
        return NULL;
    }

    buf->buf_paddr = (g2d_phys_addr_t)physAddr;
    buf->buf_size = size;
    buf->buf_handle = NULL;
    buf->buf_vaddr = NULL;

    return buf;
}
