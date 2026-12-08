from omnomnom.meters.battery import BatteryMeter


def _bat(root, status="Discharging", power_uw=12_500_000, energy_uwh=40_000_000, use_current=False):
    b = root / "BAT0"
    b.mkdir()
    (b / "type").write_text("Battery\n")
    (b / "status").write_text(status + "\n")
    (b / "capacity").write_text("80\n")
    if use_current:
        (b / "current_now").write_text("1000000\n")  # 1 A
        (b / "voltage_now").write_text("12000000\n")  # 12 V
        (b / "charge_now").write_text("3000000\n")  # 3 Ah
    else:
        (b / "power_now").write_text(f"{power_uw}\n")
        (b / "energy_now").write_text(f"{energy_uwh}\n")
    ac = root / "AC"
    ac.mkdir()
    (ac / "type").write_text("Mains\n")
    return b


def test_discharging(tmp_path):
    _bat(tmp_path)
    m = BatteryMeter(str(tmp_path), platform="linux")
    assert m.available().ok
    m.open()
    s = m.sample()
    assert s["battery.power_w"] == 12.5
    assert s["battery.energy_wh"] == 40.0
    assert s["battery.percent"] == 80
    assert m.energy_domains() == {"battery": "system"}


def test_current_voltage_fallback(tmp_path):
    _bat(tmp_path, use_current=True)
    m = BatteryMeter(str(tmp_path), platform="linux")
    m.open()
    s = m.sample()
    assert s["battery.power_w"] == 12.0
    assert s["battery.energy_wh"] == 36.0


def test_charging_gives_no_power(tmp_path):
    _bat(tmp_path, status="Charging")
    m = BatteryMeter(str(tmp_path), platform="linux")
    m.open()
    assert m.sample()["battery.power_w"] is None


def test_windows_parsing(monkeypatch):
    m = BatteryMeter(platform="win32")
    monkeypatch.setattr(m, "_windows_query", lambda: [
        {"DischargeRate": 15000, "RemainingCapacity": 42000, "Discharging": True, "PowerOnline": False}])
    s = m.sample()
    assert s["battery.power_w"] == 15.0 and s["battery.energy_wh"] == 42.0
    assert m.max_hz <= 0.5
