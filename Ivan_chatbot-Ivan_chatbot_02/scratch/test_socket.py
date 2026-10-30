import socket

try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2.0)
    s.connect(("127.0.0.1", 5432))
    print("IPv4 connected!")
    s.close()
except Exception as e:
    print("IPv4 failed:", e)

try:
    s6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    s6.settimeout(2.0)
    s6.connect(("::1", 5432))
    print("IPv6 connected!")
    s6.close()
except Exception as e:
    print("IPv6 failed:", e)
