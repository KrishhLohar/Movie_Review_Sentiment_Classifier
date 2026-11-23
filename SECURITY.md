# Security and privacy

Use locally. The application binds to 127.0.0.1 and does not persist review inputs. Dependencies and model artifacts must come from a trusted source. Never load an untrusted joblib/pickle file. A checksum is integrity evidence, not a signature or authenticity guarantee. No model upload is supported. Private report/dataset paths should not be posted in public issue reports. Input size/type is validated, dynamic text is escaped in the frontend, and the UI uses local assets. Public deployment requires access control and abuse/resource limits beyond this local release.
