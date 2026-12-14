CC ?= arm-linux-gnueabihf-gcc
CFLAGS ?= -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=c11
CFLAGS += -Wall -Wextra -Werror
LDLIBS += -liio -lm -pthread
LDFLAGS += -Wl,--allow-shlib-undefined -s

.PHONY: all clean
all: edge_rx_daemon

edge_rx_daemon: edge_rx_daemon.c wifi_lsig.c protocol.h wifi_lsig.h capture_queue.h
	$(CC) $(CFLAGS) -o $@ edge_rx_daemon.c wifi_lsig.c $(LDFLAGS) $(LDLIBS)

clean:
	$(RM) edge_rx_daemon
