# Graphics capture (status: NOT validated)

RenderDoc/PIX can launch `RAISRStudio.exe --headless ...` unmodified (a single compute dispatch per `Run`). **Not yet implemented:** GPU event markers (`PIXBeginEvent`/`SetMarker`), D3D12 resource names (`SetName`), the optional RenderDoc in-application API, and any capture-based validation. No RenderDoc or PIX capture was taken; none of §29.4 was executed. Planned names are listed in `docs/work/phase4.md` §29.2.
