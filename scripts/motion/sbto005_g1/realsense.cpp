// Copyright Motphys Technology Co., Ltd. 2025, 2026
// SPDX-License-Identifier: Apache-2.0

#include <librealsense2/rs.hpp>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>

// Pipe one rectified Z16 stream to the controller. Stdout carries binary data only.
int main() try {
    constexpr int width = 848, height = 480;
    rs2::pipeline pipe;
    rs2::config config;
    config.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, 60);
    pipe.start(config);
    for (;;) {
        auto frame = pipe.wait_for_frames(1000).get_depth_frame();
        if (!frame || frame.get_stride_in_bytes() != width * 2) {
            throw std::runtime_error("Expected tightly packed 848x480 Z16 depth");
        }
        auto intr = frame.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
        const uint64_t number = frame.get_frame_number();
        const uint64_t arrival = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const double timestamp = frame.get_timestamp();
        const float calibration[] = {frame.get_units(), intr.fx, intr.fy, intr.ppx, intr.ppy};
        std::cout.write(reinterpret_cast<const char*>(&number), sizeof(number));
        std::cout.write(reinterpret_cast<const char*>(&arrival), sizeof(arrival));
        std::cout.write(reinterpret_cast<const char*>(&timestamp), sizeof(timestamp));
        std::cout.write(reinterpret_cast<const char*>(calibration), sizeof(calibration));
        std::cout.write(reinterpret_cast<const char*>(frame.get_data()), width * height * 2);
        if (!std::cout.flush()) return 1;
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
