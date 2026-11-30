# Build on the KV260 against the running kernel:
#   sudo apt install build-essential linux-headers-$(uname -r)
#   make && sudo insmod r8accel.ko
obj-m := r8accel.o
KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
