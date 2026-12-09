#!/usr/bin/env python3
"""Offline unit tests for tools/vm/run_vfio_guest.py helpers."""
from __future__ import annotations

import errno
import gzip
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/vm"))

import run_vfio_guest as vfio  # noqa: E402


class TestVfioBoot(unittest.TestCase):
    release = "6.17.1-vfio-fixture"

    @staticmethod
    def image(version, payload=b""):
        header = bytearray(0x300)
        header[0x202:0x206] = b"HdrS"
        header[0x20e:0x210] = (0x100).to_bytes(2, "little")
        return bytes(header) + version.encode() + b"\0" + payload

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.cache = root / "target/vm/vmlinuz"
        self.cache.parent.mkdir(parents=True)
        (root / "reports").mkdir()
        self.modules_image = root / "system-kernel"
        self.boot_image = root / "boot-kernel"
        self.output = root / "target/vm-vfio"
        taint = root / "tainted"
        taint.write_text("0")
        paths = {f"/usr/lib/modules/{self.release}/vmlinuz": self.modules_image,
                 f"/boot/vmlinuz-{self.release}": self.boot_image, "/proc/sys/kernel/tainted": taint}
        self.argv = ["vfio", "--bdf", "0000:01:00.0", "--cmd", "first command"]
        for patcher in (
            mock.patch.object(vfio, "ROOT", root), mock.patch.object(vfio, "OUT", self.output),
            mock.patch.object(vfio, "VMLINUZ", self.cache),
            mock.patch.object(vfio, "Path", side_effect=lambda p: paths.get(str(p), Path(p))),
            mock.patch.object(os, "uname", return_value=mock.Mock(release=self.release)),
            mock.patch.dict(os.environ, KERNEL_UNAME="6.9.4-other", NV_RS_VMLINUZ=str(self.cache)),
            mock.patch.object(sys, "argv", self.argv), mock.patch("builtins.print"),
        ):
            stack.enter_context(patcher)
        self.bind = stack.enter_context(mock.patch.object(vfio, "ensure_vfio_bound"))
        self.build = stack.enter_context(mock.patch.object(vfio, "build_initramfs"))
        self.run = stack.enter_context(mock.patch.object(subprocess, "run"))
        self.success = subprocess.CompletedProcess([], 0, "NV_RS_VFIO_RUN_END rc=0\nNV_RS_VFIO_RMMOD_OK\n", "")

    def test_vfio_boots_a_private_image_matching_its_modules(self):
        def bound(*args, **kwargs):
            snapshots = [p.read_bytes() for p in self.output.rglob("vmlinuz")]
            self.assertIn(expected, snapshots, "VFIO must stage the kernel before binding")
            self.cache.write_bytes(self.image("6.9.4-other"))

        def launch(cmd, **kwargs):
            self.assertEqual(Path(cmd[cmd.index("-kernel") + 1]).read_bytes(), expected)
            return self.success

        self.bind.side_effect = bound
        self.run.side_effect = launch
        for cached in (self.release, "6.9.4-other"):
            with self.subTest(cached=cached):
                self.cache.write_bytes(self.image(cached, b"custom"))
                self.modules_image.write_bytes(self.image(self.release, b"installed"))
                expected = self.cache.read_bytes() if cached == self.release else self.modules_image.read_bytes()
                self.assertEqual(vfio.main(), 0)
        for bad in (self.image("6.9.4-other"), b"unidentifiable", b""):
            with self.subTest(bad_image=bad[-16:]):
                self.bind.reset_mock()
                self.modules_image.write_bytes(bad)
                with self.assertRaises(RuntimeError):
                    vfio.main()
                self.bind.assert_not_called()
        expected = self.image(self.release, b"boot")
        self.boot_image.write_bytes(expected)
        for bad in (self.image("6.9.4-other"), b"unidentifiable", b""):
            with self.subTest(boot_fallback=bad[-16:]):
                self.modules_image.write_bytes(bad)
                self.assertEqual(vfio.main(), 0)
        self.modules_image.unlink()
        self.assertEqual(vfio.main(), 0)

    def test_overlapping_same_tag_runs_keep_their_own_boot_files(self):
        def build(command, params, driver, folder, archive, *args):
            archive.write_text(command)

        def launch(cmd, **kwargs):
            kernel = Path(cmd[cmd.index("-kernel") + 1])
            initrd = Path(cmd[cmd.index("-initrd") + 1])
            if runs:
                self.assertNotEqual(kernel, runs[0][0])
                self.assertNotEqual(initrd, runs[0][1])
                runs.append((kernel, initrd))
                self.assertEqual(kernel.read_bytes(), second)
                self.assertEqual(initrd.read_text(), "second command")
                if fail_second:
                    raise OSError("second QEMU failed to start")
                return self.success
            runs.append((kernel, initrd))
            self.cache.write_bytes(second)
            with mock.patch.object(sys, "argv", self.argv[:-1] + ["second command"]):
                if fail_second:
                    with self.assertRaisesRegex(OSError, "second QEMU failed"):
                        vfio.main()
                else:
                    self.assertEqual(vfio.main(), 0)
            self.assertEqual(kernel.read_bytes(), first)
            self.assertEqual(initrd.read_text(), "first command")
            return self.success

        self.build.side_effect = build
        self.run.side_effect = launch
        first = self.image(self.release, b"first custom boot")
        second = self.image(self.release, b"second custom boot")
        for fail_second in (False, True):
            with self.subTest(fail_second=fail_second):
                runs = []
                self.cache.write_bytes(first)
                self.assertEqual(vfio.main(), 0)
                self.assertEqual(len(runs), 2)
                self.assertFalse(any(path.exists() for run in runs for path in run))

    def test_unreadable_modules_image_falls_back_to_boot(self):
        self.modules_image.write_bytes(self.image(self.release, b"modules"))
        expected = self.image(self.release, b"boot")
        self.boot_image.write_bytes(expected)
        path_open = Path.open

        def open_file(path, *args, **kwargs):
            if path == self.modules_image:
                if denied:
                    raise PermissionError("protected modules image")
                reader = mock.MagicMock()
                reader.read.side_effect = OSError(errno.EIO, "could not read kernel image")
                return reader
            return path_open(path, *args, **kwargs)

        def run(cmd, **kwargs):
            if cmd[:3] == ["sudo", "-n", "cat"]:
                self.assertEqual(cmd[3], str(self.modules_image))
                raise subprocess.CalledProcessError(1, cmd)
            self.assertEqual(Path(cmd[cmd.index("-kernel") + 1]).read_bytes(), expected)
            return self.success

        self.run.side_effect = run
        with mock.patch.object(Path, "open", open_file):
            for denied in (False, True):
                with self.subTest(permission_denied=denied):
                    self.assertEqual(vfio.main(), 0)

    def test_snapshot_write_failure_propagates_before_binding(self):
        self.cache.write_bytes(self.image(self.release))
        path_open = Path.open

        def open_file(path, mode="r", *args, **kwargs):
            if mode == "wb" and path.is_relative_to(self.output):
                raise OSError(errno.ENOSPC, "cannot stage kernel")
            return path_open(path, mode, *args, **kwargs)

        with mock.patch.object(Path, "open", open_file), self.assertRaises(OSError) as exc:
            vfio.main()
        self.assertEqual(exc.exception.errno, errno.ENOSPC)
        self.bind.assert_not_called()
        self.run.assert_not_called()


class TestVfioGuestHelpers(unittest.TestCase):
    def test_resolve_and_stage_uncompressed_and_gzip_kmods(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kbase = Path(td) / "mods"
            dst = Path(td) / "staged"
            (kbase / "kernel/fs/9p").mkdir(parents=True)
            (kbase / "kernel/fs/netfs").mkdir(parents=True)
            dst.mkdir()

            payload = b"\x7fELF-mock-kmod"
            (kbase / "kernel/fs/9p/9p.ko").write_bytes(payload)
            with gzip.open(kbase / "kernel/fs/netfs/netfs.ko.gz", "wb") as gz:
                gz.write(payload)

            p_raw = vfio.resolve_host_kmod(kbase, "kernel/fs/9p/9p.ko")
            self.assertEqual(p_raw, kbase / "kernel/fs/9p/9p.ko")
            out_raw = vfio.stage_kmod(p_raw, dst, "9p")
            self.assertEqual(out_raw.read_bytes(), payload)

            p_gz = vfio.resolve_host_kmod(kbase, "kernel/fs/netfs/netfs.ko")
            self.assertEqual(p_gz, kbase / "kernel/fs/netfs/netfs.ko.gz")
            out_gz = vfio.stage_kmod(p_gz, dst, "netfs")
            self.assertEqual(out_gz.read_bytes(), payload)

            self.assertIsNone(vfio.resolve_host_kmod(kbase, "kernel/fs/fscache/fscache.ko"))

    def test_clean_unload_supports_gsp_rm_and_gv100(self) -> None:
        # Stock driver always passes clean_unload check (unless kernel Oops/BUG/panic).
        self.assertTrue(vfio.check_clean_unload("", "stock"))
        self.assertFalse(vfio.check_clean_unload("Oops: 0000 [#1]\n", "stock"))
        # Clean Rust run without GV100 GR bring-up notes passes when RMMOD_OK is present.
        self.assertTrue(vfio.check_clean_unload("NV_RS_VFIO_RMMOD_OK", "rust"))
        self.assertFalse(vfio.check_clean_unload("", "rust"))
        # GV100 GR bring-up path requires teardown sentinel `4752001a 00000000`.
        self.assertTrue(
            vfio.check_clean_unload(
                "bringup note 47520001 00000000\n4752001a 00000000\nNV_RS_VFIO_RMMOD_OK",
                "rust",
            )
        )
        self.assertFalse(
            vfio.check_clean_unload(
                "bringup note 47520001 00000000\nNV_RS_VFIO_RMMOD_OK",
                "rust",
            )
        )
        # GA10x / GA107M GSP-RM path passes with GSP-RM up + RMMOD_OK and no errors.
        gsp_ok = "ga10x: GSP-RM up: ms after booter-load, result 42 0 0 0\nga10x: booter-unload: result, WPR2 lo, hi 0 0 0 0\nNV_RS_VFIO_RMMOD_OK\n"
        self.assertTrue(vfio.check_clean_unload(gsp_ok, "rust"))
        # GSP-RM unload error or kernel Oops fails even if RMMOD_OK appears.
        self.assertFalse(
            vfio.check_clean_unload(gsp_ok + "ga10x: unload: falcon reset failed\n", "rust")
        )
        self.assertFalse(
            vfio.check_clean_unload(
                gsp_ok + "ga10x: GSP-RM not confirmed stopped: its system memory is kept\n",
                "rust",
            )
        )
        self.assertFalse(vfio.check_clean_unload(gsp_ok + "Oops: 0000 [#1]\n", "rust"))

    def test_check_no_active_gpu_clients_blocks_held_node_and_allows_free_node(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev = root / "dev"
            proc = root / "proc"
            sysfs = root / "sys"
            (dev / "dri/by-path").mkdir(parents=True)
            node0 = dev / "nvidia0"
            node1 = dev / "nvidia1"
            ctl = dev / "nvidiactl"
            for n in (node0, node1, ctl):
                n.write_bytes(b"")
            card0 = dev / "dri/card0"
            card1 = dev / "dri/card1"
            for c in (card0, card1):
                c.write_bytes(b"")
            (dev / "dri/by-path/pci-0000:01:00.0-card").symlink_to(card0)
            (dev / "dri/by-path/pci-0000:02:00.0-card").symlink_to(card1)

            # Two GPUs under /proc/driver/nvidia/gpus: GPU 0 = 0000:01:00.0, GPU 1 = 0000:02:00.0.
            g0 = proc / "driver/nvidia/gpus/0000:01:00.0"
            g1 = proc / "driver/nvidia/gpus/0000:02:00.0"
            g0.mkdir(parents=True)
            g1.mkdir(parents=True)
            (g0 / "information").write_text("Model: GPU0\nDevice Minor: \t 0\n")
            (g1 / "information").write_text("Model: GPU1\nDevice Minor: \t 1\n")

            held: set[str] = set()

            def fake_fuser(cmd, **_kwargs):
                self.assertEqual(cmd[:2], ["fuser", "-v"])
                busy = [n for n in cmd[2:] if n in held]
                if busy:
                    return subprocess.CompletedProcess(cmd, 0, "1234", f"{busy[0]}: 1234")
                return subprocess.CompletedProcess(cmd, 1, "", "")

            with (
                mock.patch.object(vfio.os, "geteuid", return_value=0),
                mock.patch.object(vfio.subprocess, "run", side_effect=fake_fuser),
            ):
                # Another GPU's client holding nvidia1 + nvidiactl must NOT block idle GPU 0.
                held.update({str(node1.resolve()), str(ctl.resolve())})
                vfio.check_no_active_gpu_clients(
                    "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                )

                # Active holder on target GPU's nvidia0 -> RuntimeError.
                held.clear()
                held.add(str(node0.resolve()))
                with self.assertRaises(RuntimeError) as ctx:
                    vfio.check_no_active_gpu_clients(
                        "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                    )
                self.assertIn("refusing to unbind 0000:01:00.0", str(ctx.exception))

                # Active holder on target GPU's DRI card -> RuntimeError.
                held.clear()
                held.add(str(card0.resolve()))
                with self.assertRaises(RuntimeError):
                    vfio.check_no_active_gpu_clients(
                        "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                    )

                # Closed -> allowed.
                held.clear()
                vfio.check_no_active_gpu_clients(
                    "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                )

                # Single-GPU host: shared nvidiactl holder blocks unbind of the sole GPU.
                (g1 / "information").unlink()
                g1.rmdir()
                held.add(str(ctl.resolve()))
                with self.assertRaises(RuntimeError):
                    vfio.check_no_active_gpu_clients(
                        "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                    )

            # Unexpected fuser error -> fail closed.
            fake_err = subprocess.CompletedProcess(["fuser"], 2, "", "fuser failed")
            with (
                mock.patch.object(vfio.os, "geteuid", return_value=0),
                mock.patch.object(vfio.subprocess, "run", return_value=fake_err),
            ):
                with self.assertRaises(RuntimeError):
                    vfio.check_no_active_gpu_clients(
                        "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                    )

    def test_check_no_active_gpu_clients_requires_privileged_visibility_for_non_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev = root / "dev"
            proc = root / "proc"
            sysfs = root / "sys"
            dev.mkdir()
            (dev / "nvidia0").write_bytes(b"")
            g0 = proc / "driver/nvidia/gpus/0000:01:00.0"
            g0.mkdir(parents=True)
            (g0 / "information").write_text("Device Minor: 0\n")

            with mock.patch.object(vfio.os, "geteuid", return_value=1000):
                # sudo -n auth failure exits 1 -> must NOT be mistaken for idle GPU!
                sudo_denied = subprocess.CompletedProcess(
                    ["sudo"], 1, "", "sudo: a password is required"
                )
                with mock.patch.object(vfio.subprocess, "run", return_value=sudo_denied) as mrun:
                    with self.assertRaises(RuntimeError) as ctx:
                        vfio.check_no_active_gpu_clients(
                            "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                        )
                    self.assertIn("complete GPU client visibility", str(ctx.exception))
                    self.assertEqual(mrun.call_args.args[0][:2], ["sudo", "-n"])

                # Privileged fuser finds active holder -> exit 0 -> RuntimeError.
                sudo_busy = subprocess.CompletedProcess(["sudo"], 0, "1234", "nvidia0: 1234")
                with mock.patch.object(vfio.subprocess, "run", return_value=sudo_busy):
                    with self.assertRaises(RuntimeError) as ctx:
                        vfio.check_no_active_gpu_clients(
                            "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                        )
                    self.assertIn("refusing to unbind", str(ctx.exception))

                # Privileged fuser confirms zero holders -> sentinel exit 42 -> allowed.
                sudo_idle = subprocess.CompletedProcess(["sudo"], 42, "", "")
                with mock.patch.object(vfio.subprocess, "run", return_value=sudo_idle):
                    vfio.check_no_active_gpu_clients(
                        "0000:01:00.0", dev_root=dev, proc_root=proc, sys_root=sysfs
                    )


class BoundDriverTests(unittest.TestCase):
    """`ensure_vfio_bind` must cope with a host that has never loaded vfio-pci.

    The driver directory it writes to is created by the module load, so on a fresh host the
    bind fails with a bare traceback unless the module is loaded first. The lookup is also
    used to decide that an EBUSY from the explicit bind is success (driver_override can make
    the driver core bind the device on its own).
    """

    def test_unbound_device_has_no_driver(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bus/pci/devices/0000:01:00.0").mkdir(parents=True)
            self.assertIsNone(vfio.bound_driver("0000:01:00.0", sys_root=root))

    def test_bound_device_reports_the_driver_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev = root / "bus/pci/devices/0000:01:00.0"
            dev.mkdir(parents=True)
            (root / "bus/pci/drivers/vfio-pci").mkdir(parents=True)
            (dev / "driver").symlink_to(root / "bus/pci/drivers/vfio-pci")
            self.assertEqual(vfio.bound_driver("0000:01:00.0", sys_root=root), "vfio-pci")


class IommuGroupValidationTests(unittest.TestCase):
    """Desktop/laptop Intel chipsets commonly put the GPU's root port (`00:01.0`) in the
    same IOMMU group as the GPU's own slot (`01:00.x`). That root port is a different
    `domain:bus:slot` from the GPU, so it must be told apart from a genuinely unrelated
    device on another slot sharing the group by misconfiguration or a missing ACS quirk --
    including another bridge that happens to share the group but is NOT the GPU's own
    parent (e.g. a second GPU's root port swept into the same group).
    """

    def _stage_tree(self, sys_root: Path):
        """Builds a sysfs-like tree: pci0000:00/0000:00:01.0/{0000:01:00.0,0000:01:00.1}
        with 0000:00:01.0 as a real PCI-to-PCI bridge and 0000:00:01.0 as the GPU's actual
        sysfs parent (resolved by parent_bdf() via the bus/pci/devices symlinks)."""
        pci_root = sys_root / "devices/pci0000:00"
        real_parent = pci_root / "0000:00:01.0"
        gpu_dir = real_parent / "0000:01:00.0"
        gpu_fn1_dir = real_parent / "0000:01:00.1"
        gpu_dir.mkdir(parents=True)
        gpu_fn1_dir.mkdir()
        (real_parent / "class").write_text("0x060400\n")
        bus_devices = sys_root / "bus/pci/devices"
        bus_devices.mkdir(parents=True)
        (bus_devices / "0000:00:01.0").symlink_to(real_parent)
        (bus_devices / "0000:01:00.0").symlink_to(gpu_dir)
        (bus_devices / "0000:01:00.1").symlink_to(gpu_fn1_dir)
        return pci_root, bus_devices

    def test_same_slot_multifunction_group_has_no_foreign_members(self) -> None:
        self.assertEqual(
            vfio.validate_iommu_group(
                "0000:01:00.0",
                ["0000:01:00.1", "0000:01:00.0", "0000:01:00.2", "0000:01:00.3"],
            ),
            ["0000:01:00.0", "0000:01:00.1", "0000:01:00.2", "0000:01:00.3"],
        )

    def test_upstream_pci_bridge_that_is_the_gpus_actual_parent_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            self._stage_tree(sys_root)
            result = vfio.validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                sys_root=sys_root,
            )
            self.assertEqual(result, ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"])

    def test_bindable_members_never_includes_the_accepted_bridge(self) -> None:
        self.assertEqual(
            vfio.bindable_members(
                "0000:01:00.0", ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"]
            ),
            ["0000:01:00.0", "0000:01:00.1"],
        )

    def test_a_bridge_that_is_not_the_gpus_own_parent_is_still_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            pci_root, bus_devices = self._stage_tree(sys_root)
            # Same bridge class, but a different BDF -- not 0000:01:00.0's sysfs parent.
            other_bridge = pci_root / "0000:00:03.0"
            other_bridge.mkdir()
            (other_bridge / "class").write_text("0x060400\n")
            (bus_devices / "0000:00:03.0").symlink_to(other_bridge)
            with self.assertRaises(RuntimeError):
                vfio.validate_iommu_group(
                    "0000:01:00.0",
                    ["0000:00:03.0", "0000:01:00.0", "0000:01:00.1"],
                    sys_root=sys_root,
                )

    def test_non_bridge_device_on_a_different_slot_is_still_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            pci_root, bus_devices = self._stage_tree(sys_root)
            other = pci_root / "0000:02:00.0"
            other.mkdir()
            (other / "class").write_text("0x020000\n")  # Ethernet controller, not a bridge
            (bus_devices / "0000:02:00.0").symlink_to(other)
            with self.assertRaises(RuntimeError):
                vfio.validate_iommu_group(
                    "0000:01:00.0",
                    ["0000:00:01.0", "0000:01:00.0", "0000:02:00.0"],
                    sys_root=sys_root,
                )

    def test_parent_bridge_with_missing_class_file_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            pci_root, _ = self._stage_tree(sys_root)
            (pci_root / "0000:00:01.0" / "class").unlink()
            with self.assertRaises(RuntimeError):
                vfio.validate_iommu_group(
                    "0000:01:00.0",
                    ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                    sys_root=sys_root,
                )

    def test_parent_bridge_with_malformed_class_file_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            pci_root, _ = self._stage_tree(sys_root)
            (pci_root / "0000:00:01.0" / "class").write_text("not-a-hex-value\n")
            with self.assertRaises(RuntimeError):
                vfio.validate_iommu_group(
                    "0000:01:00.0",
                    ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                    sys_root=sys_root,
                )

    def test_parent_device_whose_class_is_not_a_bridge_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            pci_root, _ = self._stage_tree(sys_root)
            # Host bridge (0x0600), not a PCI-to-PCI bridge (0x0604) -- same parent BDF,
            # wrong class.
            (pci_root / "0000:00:01.0" / "class").write_text("0x060000\n")
            with self.assertRaises(RuntimeError):
                vfio.validate_iommu_group(
                    "0000:01:00.0",
                    ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                    sys_root=sys_root,
                )

    def test_parent_bridge_bound_to_a_non_pcieport_driver_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            pci_root, _ = self._stage_tree(sys_root)
            other_driver_dir = sys_root / "bus/pci/drivers/some_other_driver"
            other_driver_dir.mkdir(parents=True)
            (pci_root / "0000:00:01.0" / "driver").symlink_to(other_driver_dir)
            with self.assertRaises(RuntimeError):
                vfio.validate_iommu_group(
                    "0000:01:00.0",
                    ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                    sys_root=sys_root,
                )

    def test_parent_bridge_bound_to_pcieport_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            pci_root, _ = self._stage_tree(sys_root)
            pcieport_dir = sys_root / "bus/pci/drivers/pcieport"
            pcieport_dir.mkdir(parents=True)
            (pci_root / "0000:00:01.0" / "driver").symlink_to(pcieport_dir)
            result = vfio.validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                sys_root=sys_root,
            )
            self.assertEqual(result, ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"])

    def test_unreadable_class_file_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td)
            # No /class file and no parent symlink staged for 0000:00:01.0 at all:
            # pci_class() and parent_bdf() both return None, which must NOT be mistaken
            # for an accepted bridge.
            with self.assertRaises(RuntimeError):
                vfio.validate_iommu_group(
                    "0000:01:00.0",
                    ["0000:00:01.0", "0000:01:00.0"],
                    sys_root=sys_root,
                )


class GuestCpuTests(unittest.TestCase):
    """The guest must clamp its physical address width to the host IOMMU aperture.

    With `host-phys-bits=on` alone, q35 places the GPU's 64-bit BARs far above the window a
    39-bit DMAR advertises and every BAR map fails with `VFIO_MAP_DMA ... EINVAL`.
    """

    def test_default_clamps_phys_bits_to_iommu_width(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NV_RS_VM_CPU", None)
            self.assertEqual(
                vfio.guest_cpu(), "host,host-phys-bits=on,host-phys-bits-limit=39"
            )

    def test_phys_bits_alone_is_not_the_default(self) -> None:
        # phys-bits=39 only warns about the mismatch; it does not move the 64-bit hole.
        self.assertNotEqual(vfio.DEFAULT_GUEST_CPU, "host,phys-bits=39")

    def test_env_override_is_honoured(self) -> None:
        with mock.patch.dict(os.environ, {"NV_RS_VM_CPU": "host,phys-bits=39"}, clear=False):
            self.assertEqual(vfio.guest_cpu(), "host,phys-bits=39")

    def test_eight_gpu_window_expands_phys_bits_limit(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NV_RS_VM_CPU", None)
            # 8 GPUs: 16 GiB RAM + 512 GiB 64-bit PCI hole cannot fit in 39 bits (512 GiB).
            self.assertEqual(
                vfio.guest_cpu(ram_mb=16384, hole64_gb=512),
                "host,host-phys-bits=on,host-phys-bits-limit=40",
            )


class BuildQemuCmdTests(unittest.TestCase):
    """QEMU argument assembly is pure, so its shape can be asserted without a GPU."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("NV_RS_VM_CPU", None)

    def _cmd(self, bdfs: list[str], **overrides) -> list[str]:
        kwargs = dict(
            ram_mb=4096,
            hole64_gb=64,
            root=Path("/repo"),
            extra_args=[],
            vmlinuz=Path("/repo/target/vm-vfio/fixture/vmlinuz"),
            initramfs=Path("/repo/target/vm-vfio/initramfs.cpio.gz"),
        )
        kwargs.update(overrides)
        return vfio.build_qemu_cmd(bdfs, **kwargs)

    def test_cpu_is_the_iommu_clamped_model(self) -> None:
        cmd = self._cmd(["0000:01:00.0"])
        cpu = cmd[cmd.index("-cpu") + 1]
        self.assertEqual(cpu, vfio.DEFAULT_GUEST_CPU)
        self.assertIn("host-phys-bits-limit=39", cpu)

    def test_explicit_cpu_wins(self) -> None:
        cmd = self._cmd(["0000:01:00.0"], cpu="host,host-phys-bits=on")
        self.assertEqual(cmd[cmd.index("-cpu") + 1], "host,host-phys-bits=on")

    def test_single_gpu_gets_root_port_without_pcie_switch(self) -> None:
        cmd = self._cmd(["0000:01:00.0"])
        self.assertIn("vfio-pci,host=0000:01:00.0,bus=rp0", cmd)
        self.assertNotIn("x3130-upstream", " ".join(cmd))

    def test_multi_gpu_gets_common_pcie_switch(self) -> None:
        cmd = self._cmd(["0000:b2:00.0", "0000:b3:00.0"], hole64_gb=128)
        joined = " ".join(cmd)
        self.assertIn("x3130-upstream,id=sw_up,bus=rp0", joined)
        self.assertIn("vfio-pci,host=0000:b2:00.0,bus=sw_dn0", joined)
        self.assertIn("vfio-pci,host=0000:b3:00.0,bus=sw_dn1", joined)
        self.assertIn("q35-pcihost.pci-hole64-size=128G", joined)

    def test_boot_artifacts_and_mounts_are_wired(self) -> None:
        joined = " ".join(self._cmd(["0000:01:00.0"]))
        self.assertIn("-kernel /repo/target/vm-vfio/fixture/vmlinuz", joined)
        self.assertIn("-initrd /repo/target/vm-vfio/initramfs.cpio.gz", joined)
        self.assertIn("console=ttyS0 rdinit=/init panic=-1 nokaslr pci=realloc", joined)
        self.assertIn("local,path=/repo,mount_tag=repo", joined)
        self.assertIn("local,path=/usr,mount_tag=hostusr", joined)

    def test_extra_args_are_appended_before_kernel(self) -> None:
        cmd = self._cmd(
            ["0000:01:00.0"], extra_args=["-drive", "file=/dev/x,format=raw,if=virtio"]
        )
        self.assertLess(cmd.index("-drive"), cmd.index("-kernel"))


class StockLoadBlockTests(unittest.TestCase):
    def test_drm_insmod_is_best_effort(self) -> None:
        line = vfio.stock_drm_preload_line("6.8.12-30-pve")
        self.assertTrue(line.startswith("insmod "))
        self.assertIn("/usr/lib/modules/6.8.12-30-pve/kernel/drivers/gpu/drm/drm.ko", line)
        self.assertIn("2>/dev/null || true", line)
        # A hard `insmod ... &&` chain aborts the arm where CONFIG_DRM is built in (PVE).
        self.assertNotIn("&&", line)


class StageBusyboxTests(unittest.TestCase):
    """A dynamically linked busybox must bring its interpreter and libraries.

    Debian's /usr/bin/busybox is dynamic; without its ELF interpreter the guest kernel
    panics with "Failed to execute /init (error -2)" before any driver code runs. The shell
    path is covered by test_initramfs_build.py; this covers the Python harness.
    """

    def setUp(self) -> None:
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.fs = Path(workspace.name) / "root"
        (self.fs / "usr/lib").mkdir(parents=True)
        (self.fs / "etc").mkdir()
        # Mirror build_initramfs(): lib/lib64/sbin are symlinks into usr/.
        (self.fs / "lib").symlink_to("usr/lib")
        (self.fs / "lib64").symlink_to("usr/lib64")
        (self.fs / "sbin").symlink_to("usr/sbin")

    def _staged_libs(self) -> list[str]:
        return [p.name for p in (self.fs / "usr").rglob("*") if p.is_file()]

    def test_discovers_static_busybox_and_respects_an_explicit_source(self) -> None:
        tools = self.fs.parent / "bin"
        tools.mkdir()
        for name in ("busybox", "busybox.static"):
            binary = tools / name
            binary.write_text(f"#!/bin/sh\necho {name}\n")
            binary.chmod(0o755)
        with mock.patch.dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}", BUSYBOX=""):
            vfio.stage_busybox(self.fs)
            self.assertEqual((self.fs / "bin/busybox").read_bytes(), (tools / "busybox.static").read_bytes())
            with mock.patch.dict(os.environ, BUSYBOX=str(tools / "busybox")):
                vfio.stage_busybox(self.fs)
                self.assertEqual((self.fs / "bin/busybox").read_bytes(), (tools / "busybox").read_bytes())

    def test_dynamic_binary_stages_elf_interpreter_and_libraries(self) -> None:
        src = Path(self.fs.parent) / "fake-busybox"
        shutil.copy2(sys.executable, src)

        vfio.stage_busybox(self.fs, src=src)

        self.assertTrue((self.fs / "bin" / "busybox").is_file())
        staged = self._staged_libs()
        self.assertTrue(
            any(name.startswith("ld-linux") for name in staged),
            f"ELF interpreter was not staged: {staged}",
        )
        self.assertIn("libc.so.6", staged)

    def test_staging_works_through_the_lib_symlinks(self) -> None:
        # fs/lib is a symlink into usr/lib; creating the parent through it used to raise
        # FileExistsError and abort the build.
        src = Path(self.fs.parent) / "fake-busybox"
        shutil.copy2(sys.executable, src)

        vfio.stage_busybox(self.fs, src=src)

        self.assertTrue((self.fs / "lib").is_symlink())
        self.assertTrue((self.fs / "usr" / "lib").is_dir())

    def test_non_elf_source_copies_only_busybox(self) -> None:
        src = Path(self.fs.parent) / "shellscript"
        src.write_text("#!/bin/sh\necho hi\n")
        src.chmod(0o755)

        vfio.stage_busybox(self.fs, src=src)

        self.assertTrue((self.fs / "bin" / "busybox").is_file())
        self.assertEqual(self._staged_libs(), [])

    def test_static_busybox_detected_under_non_english_locale(self) -> None:
        # Localised ldd (de_DE) exits 1 with a translated message for static binaries; the
        # C-locale override must make it report the English text the check matches.
        src = Path(self.fs.parent) / "fake-busybox"
        shutil.copy2(sys.executable, src)

        def fake_run(cmd, **kwargs):
            env = kwargs.get("env") or {}
            if env.get("LC_ALL") == "C":
                return subprocess.CompletedProcess(cmd, 1, "", "\tnot a dynamic executable\n")
            return subprocess.CompletedProcess(
                cmd, 1, "", "\tDas Programm ist nicht dynamisch gelinkt\n"
            )

        with mock.patch.dict(vfio.os.environ, {"LC_ALL": "de_DE.UTF-8", "LANG": "de_DE.UTF-8"}):
            with mock.patch.object(vfio.subprocess, "run", side_effect=fake_run):
                vfio.stage_busybox(self.fs, src=src)

        self.assertTrue((self.fs / "bin" / "busybox").is_file())
        self.assertEqual(self._staged_libs(), [])

    def test_ldd_failure_raises_instead_of_silently_staging_only_busybox(self) -> None:
        src = Path(self.fs.parent) / "fake-busybox"
        shutil.copy2(sys.executable, src)

        with mock.patch.object(
            vfio.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(["ldd", str(src)], 30),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                vfio.stage_busybox(self.fs, src=src)
            self.assertIn("failed to inspect busybox dependencies", str(ctx.exception))

        failed = subprocess.CompletedProcess(["ldd", str(src)], 2, "", "ldd: internal error")
        with mock.patch.object(vfio.subprocess, "run", return_value=failed):
            with self.assertRaises(RuntimeError) as ctx:
                vfio.stage_busybox(self.fs, src=src)
            self.assertIn("ldd failed while inspecting busybox", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
