# Talos system extension: /manifest.yaml + /rootfs. The workflow prepares the
# build context: rootfs/ (module from bldr, firmware from upstream's
# `make install-firmware`, licences) and manifest.yaml.
FROM scratch
COPY manifest.yaml /manifest.yaml
COPY rootfs/ /rootfs/
