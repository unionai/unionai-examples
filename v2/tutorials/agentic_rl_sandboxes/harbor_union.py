"""A Harbor environment provider backed by Union VM sandboxes.

Harbor runs a trial (an agent attempting a task, then a verifier scoring it) against an *environment*:
something it can start, run commands in, copy files to and from, and stop. Harbor ships providers for
Docker and several hosted sandboxes. This one runs each environment as a Union sandbox: a microVM (or a
gVisor sandbox) on a copy-on-write fork of a **world disk** that was built once.

    TrialConfig(
        task=TaskConfig(path=task_dir),
        environment=EnvironmentConfig(
            import_path="harbor_union:UnionSandboxEnvironment",
            kwargs={"world": "analyst-world-northwind-v1"},   # a published disk, or a registered one
        ),
        ...
    )

or from the CLI: ``harbor run --env harbor_union:UnionSandboxEnvironment --ek world=<artifact> ...``.

| Harbor                        | Union sandbox                                                       |
| ----------------------------- | ------------------------------------------------------------------- |
| ``start``                     | ``env.session(name, volume=<fork of the world disk>)``              |
| ``exec``                      | ``session.run(["bash", "-c", cmd], check=False)``                    |
| ``upload_*`` / ``download_*`` | ``session.fs`` (directories travel as one tar)                      |
| ``stop``                      | close the session                                                   |
| ``get_tunnel_url(port)``      | ``session.port_url(port)``: reach a server running in the sandbox   |

Harbor tasks normally name a Docker image. Union sandboxes don't take custom images yet, so this provider
takes a world disk instead: run the image's setup steps once in a sandbox and commit its disk (see
``build_world`` in trial.py). A failure of the sandbox itself, as opposed to a command that fails, raises
``InfrastructureError`` (from records.py) so the caller retries the trial instead of scoring it 0.
"""

from __future__ import annotations

import contextlib
import io
import ipaddress
import shlex
import tarfile
import uuid
from pathlib import Path
from typing import Any

import flyte
from flyteplugins.union import sandbox
from flyteplugins.union.sandbox import SandboxVolume
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.options import EnvironmentOptions
from harbor.models.task.config import NetworkMode

from records import InfrastructureError

# World disks handed over in this process, by name. A SandboxVolume is not JSON, and Harbor writes its trial
# config to disk, so a task that already holds the volume registers it and passes the name.
WORLDS: dict[str, SandboxVolume] = {}


def register_world(name: str, volume: SandboxVolume) -> str:
    """Makes a world disk available to environments created with ``world=name``."""
    WORLDS[name] = volume
    return name


# {{docs-fragment provider-start}}
class UnionSandboxOptions(EnvironmentOptions):
    world: str
    """A registered world disk (``register_world``) or the name of a published one."""
    runtime_class: str = "microvm"
    max_duration: int = 1800
    ready_timeout: float = 300
    """How long a session may wait for a node before the trial counts it as an infrastructure failure."""
    session_name: str | None = None
    """Names the session's action. Defaults to the trial's session id."""


class UnionSandboxEnvironment(BaseEnvironment):
    """A Harbor environment that is one Union sandbox, on a copy-on-write fork of a world disk."""

    options_model = UnionSandboxOptions
    options: UnionSandboxOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.session = None  # the open sandbox session, once started
        self.session_stack = contextlib.AsyncExitStack()

    async def start(self, force_build: bool) -> None:
        """Opens one sandbox for this trial. No retry here: the trial's own retries are the only retry
        layer, so a trial never holds more sessions than it has attempts. (`force_build` is Harbor's flag for
        rebuilding a Docker image; a world disk is built once, by `build_world`, so it isn't used.)"""
        # Harbor passes kwargs as JSON, which can't hold a disk handle: a disk the calling task already holds
        # is registered in WORLDS under a name (`register_world`); any other name is a published disk.
        world = WORLDS.get(self.options.world) or await SandboxVolume.from_artifact(self.options.world)
        # The task's size, as Harbor's BaseEnvironment resolved it (`_effective_*`, overrides included).
        cpus = self._effective_cpus or self.task_env_config.cpus or 1
        memory_mb = self._effective_memory_mb or self.task_env_config.memory_mb or 2048
        env = sandbox.SandboxEnvironment(
            name="harbor-trial",
            resources=flyte.Resources(cpu=cpus, memory=f"{max(512, memory_mb)}Mi"),
            network=sandbox_network(self.network_policy),  # Harbor's policy as a sandbox network (below)
            runtime_class=self.options.runtime_class,
            max_duration=self.options.max_duration,
        )
        name = session_name(self.options.session_name or self.session_id)  # a valid session name (below)
        try:
            opening = env.session(name, volume=world, ready_timeout=self.options.ready_timeout)
            self.session = await self.session_stack.enter_async_context(opening)
            # Harbor's BaseEnvironment: create the directories Harbor writes to (logs, outputs) in the sandbox.
            await self.ensure_dirs(self._mount_targets(writable_only=True))
        except sandbox.SandboxSessionError as e:  # not ready in time, refused, or lost while starting
            await self.stop(delete=True)  # closes whatever was opened
            raise InfrastructureError(f"sandbox did not start: {e}") from e  # Flyte retries the trial

    # {{/docs-fragment provider-start}}

    # {{docs-fragment provider-exec}}
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        """Runs a shell command in the sandbox. A failing command is a result for the agent; a lost
        sandbox is an InfrastructureError. `user` is part of Harbor's interface and isn't used here:
        commands run as the sandbox's default user."""
        # A session's commands start under /work; any other directory is entered by the command itself.
        workdir = cwd or self.task_env_config.workdir
        if workdir:  # a directory that's missing fails the whole command: `cd d && a; b` would run `b` elsewhere
            command = f"cd {shlex.quote(workdir)} || exit 1\n{command}"
        try:
            # `running_session()` is the open session (or InfrastructureError); `_merge_env` is Harbor's: the
            # task's environment variables plus this call's.
            result = await self.running_session().run(
                ["/bin/bash", "-c", command], env=self._merge_env(env) or None, timeout=timeout_sec, check=False
            )
        except sandbox.SandboxSessionError as e:  # includes SandboxSessionEnded: the VM is gone
            raise InfrastructureError(f"sandbox lost during exec: {e}") from e
        exit_code = 124 if result.timed_out else result.exit_code  # 124: what GNU `timeout` returns
        return ExecResult(stdout=result.stdout, stderr=result.stderr, return_code=exit_code)

    # {{/docs-fragment provider-exec}}

    async def stop(self, delete: bool) -> None:
        """Closes the session. A session that already ended has nothing to close."""
        stack = self.session_stack
        self.session_stack = contextlib.AsyncExitStack()  # a fresh stack, so stop() is safe to call twice
        self.session = None
        with contextlib.suppress(Exception):
            await stack.aclose()

    def get_tunnel_url(self, port: int) -> str:
        """The URL of a server listening on ``port`` in the sandbox. It carries the session's token: keep it
        in the process that drives the trial."""
        return self.running_session().port_url(port)

    # --- files ---------------------------------------------------------------------------------------------

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await self.transfer(lambda fs: fs.upload(str(source_path), target_path))

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        """Sends the directory as one tar archive, then unpacks it in the sandbox."""
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for p in sorted(Path(source_dir).rglob("*")):
                tar.add(p, arcname=str(p.relative_to(source_dir)), recursive=False)
        remote = f"/tmp/.upload-{uuid.uuid4().hex[:8]}.tar.gz"
        await self.transfer(lambda fs: fs.write_bytes(remote, archive.getvalue()))
        target = shlex.quote(target_dir)
        unpacked = await self.exec(f"mkdir -p {target} && tar -xzf {remote} -C {target} && rm -f {remote}")
        if unpacked.return_code:
            raise InfrastructureError(f"upload to {target_dir} failed: {unpacked.stderr or unpacked.stdout}")

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        await self.transfer(lambda fs: fs.download(source_path, str(target_path)))

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        """Packs the directory into one tar archive in the sandbox, then fetches and unpacks it here."""
        remote = f"/tmp/.download-{uuid.uuid4().hex[:8]}.tar.gz"
        packed = await self.exec(f"tar -czf {remote} -C {shlex.quote(source_dir)} .")
        if packed.return_code:
            raise InfrastructureError(f"download of {source_dir} failed: {packed.stderr or packed.stdout}")
        data = await self.transfer(lambda fs: fs.read_bytes(remote))
        Path(target_dir).mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            tar.extractall(target_dir, filter="data")
        await self.exec(f"rm -f {remote}")

    # --- what Harbor asks of every provider ----------------------------------------------------------------

    @staticmethod
    def type() -> str:
        return "union-sandbox"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        # The network is set when the session starts and enforced outside the VM.
        return EnvironmentCapabilities(
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            network_allowlist_wildcard_hostnames=True,
            network_allowlist_ipv4_cidrs=True,
        )

    def _validate_definition(self) -> None:
        # The world disk stands in for environment/Dockerfile, so there is no file to check.
        if not self.options.world:
            raise ValueError("UnionSandboxEnvironment needs kwargs.world: a world disk to start from")

    # --- plumbing ------------------------------------------------------------------------------------------

    def running_session(self):
        if self.session is None:
            raise InfrastructureError("the sandbox is not running")
        return self.session

    async def transfer(self, operation):
        """A file operation on the sandbox; a lost sandbox becomes an InfrastructureError."""
        try:
            return await operation(self.running_session().fs)
        except sandbox.SandboxSessionError as e:
            raise InfrastructureError(f"sandbox lost during a file transfer: {e}") from e


def sandbox_network(policy) -> sandbox.Network:
    """Harbor's network policy for a task, as a sandbox network (enforced outside the VM)."""
    if policy.network_mode == NetworkMode.NO_NETWORK:
        return sandbox.Network.blocked()
    if policy.network_mode == NetworkMode.PUBLIC:
        return sandbox.Network.internet()
    hosts = [h for h in policy.allowed_hosts if not is_cidr(h)]
    cidrs = tuple(h for h in policy.allowed_hosts if is_cidr(h))
    return sandbox.Network.allow(*hosts, cidrs=cidrs)


def session_name(raw: str) -> str:
    """A session name the sandbox accepts: lower case, letters, digits and dashes, at most 50 characters."""
    keep = "".join(c if c.isalnum() or c == "-" else "-" for c in raw.lower()).strip("-")
    return keep[:50] or "harbor-trial"


def is_cidr(host: str) -> bool:
    """An IP address or network (IPv4 or IPv6), as opposed to a hostname."""
    try:
        ipaddress.ip_network(host, strict=False)
        return True
    except ValueError:
        return False
