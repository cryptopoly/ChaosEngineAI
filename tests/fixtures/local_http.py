"""The web server of the tests' stand-ins."""

import socketserver
from http.server import ThreadingHTTPServer


class LocalHTTPServer(ThreadingHTTPServer):
    """Does not ask DNS for the name of 127.0.0.1, as ``HTTPServer`` does when it starts. A Mac on GitHub waits more
    than ten seconds for that answer, at every start."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
