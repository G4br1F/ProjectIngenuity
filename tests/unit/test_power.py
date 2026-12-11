import subprocess
from unittest.mock import patch

from ingenuity.web.server import system_shutdown


def test_logind_authorized_shutdown():
    with patch('ingenuity.web.server.subprocess.run') as run:
        run.return_value.stdout = 's "yes"\n'
        system_shutdown()
        assert run.call_args_list[0].args[0][-1] == 'CanPowerOff'
        assert run.call_args.args[0][-3:] == ['PowerOff', 'b', 'false']


def test_legacy_sudo_fallback():
    with patch('ingenuity.web.server.subprocess.run') as run:
        run.side_effect = [subprocess.CalledProcessError(1, 'busctl'), None]
        system_shutdown()
        assert run.call_args.args[0] == ['/usr/bin/sudo', '-n', '/usr/sbin/shutdown', 'now']
