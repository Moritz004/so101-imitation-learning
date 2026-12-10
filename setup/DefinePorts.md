# SETUP

Create symlinks for the cameras and the robot arms for easier work with the SO-101 robot arm.

1)  Find cameras:

        v4l2-ctl --list-devices

    or use

        lerobot-find-cameras opencv

    and check `lerobot/outputs/captured_images` which ID is which camera

2) Here, camera 4 is top, camera 6 is wrist

        udevadm info -a -p $(udevadm info -q path -n /dev/video4) | grep -E 'serial|KERNELS'
        udevadm info -a -p $(udevadm info -q path -n /dev/video6) | grep -E 'serial|KERNELS'

3) Add this info to

        sudo nano /etc/udev/rules.d/99-so101.rules

    ```bash
    # Top Camera
    SUBSYSTEM=="video4linux", KERNELS=="3-6*", ATTRS{idVendor}=="0abd", ATTRS{idProduct}=="8050", SYMLINK+="video_top"

    # Wrist Camera
    SUBSYSTEM=="video4linux", KERNELS=="3-7*", ATTRS{idVendor}=="0abd", ATTRS{idProduct}=="8050", SYMLINK+="video_wrist"

    # SO101 Robot Arm
    KERNEL=="ttyACM*", ATTRS{serial}=="5B14033507", SYMLINK+="so101_follower", MODE="0666"
    KERNEL=="ttyACM*",  ATTRS{serial}=="5B14029647", SYMLINK+="so101_leader", MODE="0666"

    ```

4)  Finally, activate with 
        
        sudo udevadm control --reload-rules
        sudo udevadm trigger

You can now use the ports `/dev/so101_follower`, `/dev/so101_leader`, `/dev/video_top` and `/dev/video_wrist` for the lerobot framework.