"""
Imports that exist only so PyInstaller bundles modules that libraries
load by name (strings) at runtime. Nothing here is used directly.
Add a line whenever the packaged app reports "No module named ...".
"""

try:
    import chromadb.telemetry.product.posthog  # noqa: F401
except ImportError:
    pass

try:
    import chromadb.api.rust  # noqa: F401
except ImportError:
    pass

# Add more as errors appear, one try block each, for example:
# try:
#     import chromadb.api.rust  # noqa: F401
# except ImportError:
#     pass

# chromadb.telemetry.product.posthog