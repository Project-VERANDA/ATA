#!/bin/sh
# ============================================================================
# TLS bootstrap for the ATA gateway container (nginx image hook).
# Plan refs: AM-09, A9.5. Runs via /docker-entrypoint.d/ in nginx:alpine.
#
# Behaviour mirrors the documented app.py / setup_nginx.sh contract:
# prefer mounted organisation certificates, fall back to self-signed.
#
# AM-09 fixes relative to the draft:
#   - recognises BOTH filename conventions: the host path's Let's Encrypt
#     fullchain.pem/privkey.pem AND server.crt/server.key;
#   - never writes into a repo-tracked directory: certificates live on a
#     mounted volume (compose mounts /etc/nginx/ssl). If the mount is
#     read-only and no certificate exists, fail loudly instead of
#     generating silently unusable self-signed certs.
# ============================================================================

set -eu

SSL_DIR="/etc/nginx/ssl"

# Resolve key material: prefer Let's Encrypt names, then server.* names.
if [ -f "$SSL_DIR/fullchain.pem" ] && [ -f "$SSL_DIR/privkey.pem" ]; then
    CRT="$SSL_DIR/fullchain.pem"
    KEY="$SSL_DIR/privkey.pem"
    echo "[ATA-TLS] Using mounted organisation certificate (fullchain.pem/privkey.pem)"
elif [ -f "$SSL_DIR/server.crt" ] && [ -f "$SSL_DIR/server.key" ]; then
    CRT="$SSL_DIR/server.crt"
    KEY="$SSL_DIR/server.key"
    echo "[ATA-TLS] Using mounted certificate (server.crt/server.key)"
else
    echo "[ATA-TLS] No certificate found in $SSL_DIR — generating self-signed"
    CN="${TLS_CN:-localhost}"

    mkdir -p "$SSL_DIR" 2>/dev/null || true
    if ! touch "$SSL_DIR/.write_test" 2>/dev/null; then
        echo "[ATA-TLS] ERROR: $SSL_DIR is not writable and no certificate is mounted." >&2
        echo "[ATA-TLS] Mount a directory containing fullchain.pem/privkey.pem (or server.crt/server.key)," >&2
        echo "[ATA-TLS] or make the mount writable for the self-signed fallback." >&2
        exit 1
    fi
    rm -f "$SSL_DIR/.write_test"

    openssl req -x509 -nodes -newkey rsa:2048 -days 825 \
        -keyout "$SSL_DIR/privkey.pem" -out "$SSL_DIR/fullchain.pem" \
        -subj "/CN=${CN}/O=ATA/OU=Speech Anonymizer"
    chmod 600 "$SSL_DIR/privkey.pem"
    echo "[ATA-TLS] Self-signed certificate written for CN=${CN}"
fi

# Publish both names so the nginx config can reference one convention
# regardless of which was mounted/generated.
if [ "$CRT" != "$SSL_DIR/server.crt" ]; then
    ln -sf "$CRT" "$SSL_DIR/server.crt"
fi
if [ "$KEY" != "$SSL_DIR/server.key" ]; then
    ln -sf "$KEY" "$SSL_DIR/server.key"
fi

echo "[ATA-TLS] Ready: $CRT"
