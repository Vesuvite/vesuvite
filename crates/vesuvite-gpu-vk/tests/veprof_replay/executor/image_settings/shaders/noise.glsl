float noise(uvec2 at, uint salt) {
    uint x = at.x * 1973u + at.y * 9277u + salt * 26699u;
    x = (x ^ (x >> 13)) * 1274126177u;
    return float((x ^ (x >> 16)) & 0xffffu) / 65535.0;
}
