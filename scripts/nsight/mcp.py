#!/usr/bin/env python3
"""Minimal stdio client of Nsight's native MCP server: mcp.py tools | mcp.py call <tool> '<json>' ..."""
import json, subprocess, sys, select, os
B = '/opt/nsight-graphics/latest/host/linux-desktop-nomad-x64/ngfx-mcp'
META = {'io.modelcontextprotocol/protocolVersion': '2026-07-28', 'io.modelcontextprotocol/clientInfo': {'name': 'local', 'version': '1.0'}, 'io.modelcontextprotocol/clientCapabilities': {}}
class Mcp:
    def __init__(s, *extra):
        env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
        env.pop('DISPLAY', None); env.pop('WAYLAND_DISPLAY', None)
        s.p = subprocess.Popen([B, '--transport', 'stdio', '--profile', 'native', '--tool-discovery', 'flat-detailed', '--log-level', 'error', *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.environ.get('MCP_ERR', '/dev/null'), 'a'), env=env)
        s.n = 0
    def send(s, m): s.p.stdin.write((json.dumps(m) + '\n').encode()); s.p.stdin.flush()
    def rpc(s, method, params, timeout=300):
        s.n += 1; params = dict(params, _meta=META); s.send(dict(jsonrpc='2.0', id=s.n, method=method, params=params))
        while True:
            if not select.select([s.p.stdout], [], [], timeout)[0]: s.p.kill(); raise TimeoutError(method)
            l = s.p.stdout.readline()
            if not l: raise EOFError(method)
            try: m = json.loads(l)
            except ValueError: continue
            if m.get('id') == s.n and 'method' not in m: return m
    def call(s, tool, args, timeout=300):
        r = s.rpc('tools/call', dict(name=tool, arguments=args), timeout)
        if 'error' in r: return r
        r = r['result']
        if 'structuredContent' in r: return r['structuredContent']
        t = ''.join(c.get('text', '') for c in r.get('content', []))
        try: return json.loads(t)
        except ValueError: return t
    def close(s): s.p.stdin.close(); s.p.terminate(); s.p.wait(20)
if __name__ == '__main__':
    m = Mcp()
    if sys.argv[1] == 'tools': print(json.dumps(m.rpc('tools/list', {})['result']['tools'], indent=1))
    else:
        for i in range(2, len(sys.argv), 2): print(json.dumps(m.call(sys.argv[i], json.loads(sys.argv[i+1])), indent=1))
    m.close()
