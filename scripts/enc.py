import base64,zlib,sys
print("import zlib,base64;exec(zlib.decompress(base64.b64decode('"+base64.b64encode(zlib.compress(open(sys.argv[1],'rb').read(),9)).decode()+"')))")
