# Run in a dedicated pwsh process. This job includes only this shell and its child processes.
if (-not [Environment]::Is64BitProcess) { throw 'Requires 64-bit Windows' }
Add-Type -TypeDefinition @"
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
public static class ProbeJob {
    [StructLayout(LayoutKind.Sequential)] struct Limits {
        public long processTime, jobTime;
        public uint flags;
        public UIntPtr wsMin, wsMax;
        public uint processCount;
        public UIntPtr affinity;
        public uint priority, scheduling;
        public ulong read, write, other, readBytes, writeBytes, otherBytes;
        public UIntPtr processBytes, jobBytes, peakProcess, peakJob;
    }
    [DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr CreateJobObjectW(IntPtr attrs, IntPtr name);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool SetInformationJobObject(IntPtr job, int type, ref Limits data, int size);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool QueryInformationJobObject(IntPtr job, int type, out Limits data, int size, IntPtr returned);
    static readonly int size = Marshal.SizeOf<Limits>();
    static IntPtr job;
    public static void Bind() {
        job = CreateJobObjectW(IntPtr.Zero, IntPtr.Zero);
        var cap = new Limits {flags = 0x200, jobBytes = (UIntPtr)2900000000u};
        if (job == IntPtr.Zero || !SetInformationJobObject(job, 9, ref cap, size)
             || !AssignProcessToJobObject(job, new IntPtr(-1))) throw new Win32Exception();
    }
    public static ulong Peak() {
        Limits result;
        if (!QueryInformationJobObject(job, 9, out result, size, IntPtr.Zero)) throw new Win32Exception();
        return (ulong)result.peakJob;
    }
}
"@
[ProbeJob]::Bind()
