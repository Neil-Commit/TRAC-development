# ESP32 output-disabled UART bench

The receiver stores requested velocities only. It contains no driver pin definitions, motor enable, servo or physical sensor reads. A positive acknowledgement reports accepted bench data. It cannot confirm real motion or a hardware stop.

## Run

Use Arduino-ESP32 3.x and select the exact target board. Open firmware/esp32/esp32.ino and build against that board. The sketch uses Serial at 115200 baud, with the board USB serial bridge as the initial bench connection. Avoid the serial monitor on the same port. If using header UART later, select its mapped port and disable any console on that line. Check the [Pi UART configuration](https://www.raspberrypi.com/documentation/computers/configuration.html) for the actual pin mapping. Grant the runtime user access to the selected serial device.

Set serial_port in config/pi-uart.json, preferably a stable /dev/serial/by-id/ path. Start with the actuator supply disconnected. The adapter allows two seconds for USB startup before clearing boot messages. A rejected handshake or lost acknowledgement requires restarting the supervisor.

~~~sh
python run.py --profile pi-uart --headless --telemetry
~~~

To run the portable receiver without a board, compile the native trial and pass its path to Python.

~~~sh
g++ -std=c++11 -O2 tests/receiver.cpp -o receiver
python receiver_trial.py ./receiver
~~~

## Wire format

One 30-byte little-endian packet becomes 60 lowercase hexadecimal characters followed by LF. CRC32 covers the first 26 binary bytes. The fields in order are version and kind (uint8), session, sequence, token and decision ID (uint32), linear mm/s and angular mrad/s (int16), lease milliseconds and flags (uint16), CRC32 (uint32). Version is 1. Kinds 1 through 4 mean HELLO, STOP, bench request and ACK. Flag bits 0 through 4 mean bench, emergency, fault, IR inhibited and output enabled. No authentication is provided. Use a dedicated local serial connection.

HELLO starts a new stopped session with a nonzero random Pi session ID. Every ACK supplies the next ESP32 challenge. STOP must complete before requests. The Pi sends fresh decisions at about 20 Hz and checks the matching ACK. Every request must advance the sequence and motion decision ID. The receiver limits requests to 0 through 500 mm/s and plus or minus 1000 mrad/s. These are simulation bounds.

The Pi sends at most 150 ms of remaining validity. The ESP32 counts that interval from challenge issuance on its own clock. A delayed command consumes the available time during transit. Missing traffic for 150 ms, an expired grant, an invalid packet or an old session clears the virtual request and disarms the receiver. A STOP never extends a grant. No independent transport heartbeat renews motion. The [ESP-IDF task watchdog](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/wdts.html) is a second mechanism for stalled firmware. Verify the board-specific watchdog and reset behavior without a debugger attached.

## Before hardware enable

- [ ] Test boot, reset and brownout with motor enable physically inactive.
- [ ] Remove power from the Pi, unplug serial, kill the supervisor and freeze each worker separately. Measure disable time independently.
- [ ] Inject bad CRC, duplicate, delayed and truncated packets. Confirm a fresh session and explicit rearm are required.
- [ ] Verify unknown, open or failed closure sensors block movement when access hardware is present. Define servo and latch behavior separately.
- [ ] Wire and test the physical emergency stop independently of software. Confirm local IR vetoes and emergency latches cannot be cleared by ordinary Pi commands.
- [ ] Verify the actuator supply, driver behavior and watchdog reset under load. Measure braking distance and set operating limits from those results.
