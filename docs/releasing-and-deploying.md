# Releasing and deploying

The fetcher runs from a GitHub release, not a checkout. Releases are built by
`.github/workflows/release.yaml` when a version tag is pushed.

## Cutting a release

From an up-to-date `main`, with CI green:

```sh
uv version --bump minor          # or patch / major; edits pyproject.toml and uv.lock
v=$(uv version --short)
git commit -am "Release $v"
git tag -a "v$v" --cleanup=whitespace -m "v$v" -m "What changed, for someone upgrading."
git push origin main "v$v"
```

The second `-m` goes at the top of the release's notes, as Markdown. Leave it
out if the merged pull requests say enough. `--cleanup=whitespace` keeps its
headings: by default `git tag`, unlike `git commit -m`, drops lines that start
with `#`, even from `-m`.

The workflow then:

1. runs the whole CI suite (Python on 3.12 and 3.14, the ffmpeg smoke tests,
   the JS, and on Alpine the tests, smoke tests and an install as below) on
   the tagged commit;
2. checks the tag is `v` + `pyproject.toml`'s version, and stops if not;
3. builds the wheel and sdist, exports `requirements.txt` from `uv.lock` with
   hashes, and writes `SHA256SUMS`;
4. publishes a release named after the tag, with those four files. Its notes
   are the tag's message, then the pull requests merged since the last release:
   a commit pushed straight to `main` isn't listed.

If any step fails, nothing is published. Fix it, delete the tag (`git tag -d
vX.Y.Z` and `git push origin :refs/tags/vX.Y.Z`), and tag again.

A published release's files and tag can't be changed, but its notes can, on its
page or with `gh release edit vX.Y.Z --notes-file notes.md`, which replaces
them all.

## Installing a release on the host

Each release goes in a venv of its own, and a symlink says which one runs:

```sh
tag=v0.1.0
base=https://github.com/mjec/matrilysin/releases/download/$tag
dir=$(mktemp -d) && cd "$dir"
curl -fsSL -O "$base/SHA256SUMS" -O "$base/requirements.txt" -O "$base/matrilysin-${tag#v}-py3-none-any.whl"
sha256sum --check --ignore-missing SHA256SUMS
uv venv --python 3.14 /opt/matrilysin/venv-$tag
uv pip install --python /opt/matrilysin/venv-$tag --require-hashes -r requirements.txt
uv pip install --python /opt/matrilysin/venv-$tag --no-deps matrilysin-${tag#v}-py3-none-any.whl
/opt/matrilysin/venv-$tag/bin/matrilysin fetch --self-test --workdir /var/lib/matrilysin --out /srv/feeds --base-url https://feeds.example/
ln -sfn venv-$tag /opt/matrilysin/venv
```

- `--python 3.14` names the Python CI tests on Alpine. Left out, `uv venv`
  takes whatever Python uv finds or downloads first.
- `--require-hashes` installs exactly the dependencies CI tested, byte for
  byte.
- `--no-deps` on the wheel stops pip resolving anything else.
- The self-test, run from the new venv before switching, checks this host's
  ffmpeg can decode and cut, and that its Expat is recent enough.
- The systemd unit in [SECURITY.md](../SECURITY.md#running-fetch) runs `/opt/matrilysin/venv/bin/matrilysin`,
  so switching the symlink is the upgrade. The next timer run picks it up.

To find the latest tag without `gh`:

```sh
curl -fsSL https://api.github.com/repos/mjec/matrilysin/releases/latest | jq -r .tag_name
```

## Running fetch

[SECURITY.md's "What the deployment must do"](../SECURITY.md#what-the-deployment-must-do)
is the checklist, with the nginx
headers `--out` must be served with and a systemd service and timer. In short:

- run fetch hourly, as its own user, able to write only its work directory and
  `--out`;
- serve `--out` from a host name of its own, with those headers;
- run `matrilysin fetch --self-test` with the same paths after upgrading
  ffmpeg or Python.

Logs are JSON, one line each, in the journal:

```sh
journalctl -u matrilysin-fetch -o cat | jq .
```

## Rolling back

Point the symlink at the previous venv:

```sh
ln -sfn venv-v0.0.9 /opt/matrilysin/venv
```

Remove old venvs once you're happy.

## What the checksums do and don't do

`SHA256SUMS` is published with the release it checks, so it catches a
corrupt or truncated download, not a tampered release. That trust rests on
GitHub and on who can push tags to the repository. See [SECURITY.md](../SECURITY.md).
