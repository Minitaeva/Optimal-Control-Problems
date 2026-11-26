    # TWIN-EXPERIMENT truth: vortex drift A=1.0 + odometry gain kappa=0.10
    a1 = 1.0 * sin(2 * pi * in1 / 20) * cos(2 * pi * in2 / 14)
    a2 = -1.0 * cos(2 * pi * in1 / 20) * sin(2 * pi * in2 / 14)
    return in4 * cos(in3) + a1, in4 * sin(in3) + a2, in5 * 1.1