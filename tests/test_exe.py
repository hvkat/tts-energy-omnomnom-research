import os
import sys

from omnomnom import _exe


def test_exe_never_uses_current_folder_on_windows(tmp_path, monkeypatch):
    bindir, cwd = tmp_path / "bin", tmp_path / "cwd"
    bindir.mkdir()
    cwd.mkdir()
    (bindir / "git.exe").write_text("")
    (cwd / "git.exe").write_text("")  # planted copy in the folder omnomnom runs from
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", str(bindir)]))
    monkeypatch.setenv("PATHEXT", ".COM;.EXE")
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    assert _exe.exe("git") == str(bindir / "git.exe")
    assert _exe.exe("powershell") == str(tmp_path / "Windows" / "System32" / "WindowsPowerShell" / "v1.0"
                                         / "powershell.exe")
    assert _exe.exe("nonexistent-tool") == "nonexistent-tool"


def test_exe_is_a_no_op_elsewhere(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert _exe.exe("git") == "git"
