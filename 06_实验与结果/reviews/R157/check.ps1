#requires -Version 7.0
# 人造复数上的恒等式抽查。只在内存运算，不估计任何渐近余项。
using namespace System.Numerics
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$one = [Complex]::One
$i = [Complex]::ImaginaryOne
$gamma = ([Math]::Sqrt(5) - 1) / 2
function Get-Perturbation([Complex]$z) {
    -$one + $i * ($gamma + 1/$gamma) * $z - $i*$gamma/($z-$i*$gamma) - $i*$gamma*$z/($one+$i*$gamma*$z)
}
# 在一般复系数上检验正反两支，避免只用实系数时误把反载波写成全共轭。
$alpha = [Complex]::new(0.25, -0.5)
$beta = [Complex]::new(0.2, 0.1)
$u = [Complex]::new(-0.75, -0.125)
$h = [Complex]::new(0.5, 0.875)
$maxResidual = 0.0
$maxRatio = 0.0
$count = 0
foreach ($k in 0..127) {
    $z = [Math]::Tan([Math]::PI * ($k+0.5) / 256)
    $r = [Math]::Sqrt(1+$z*$z)
    $unit = ($one+$i*$z)/$r
    foreach ($side in -1,1) {
        $v = $i*$side*$unit
        $vb = [Complex]::Conjugate($v)
        $kv = Get-Perturbation $v
        $kb = Get-Perturbation $vb
        $maxResidual = [Math]::Max($maxResidual, [Math]::Abs($kv.Real+$kb.Real+2))
        $ratio = (($one+$kv*0.001).Magnitude + ($one+$kb*0.001).Magnitude)/2
        $maxRatio = [Math]::Max($maxRatio,$ratio)
        foreach ($carrier in -1,1) {
            # P0=1+uZ, P1=1+hZ, Q0=alpha+uZ, Q1=beta+hZ
            $freq = $one + $i*$carrier*$z
            $opp = $one - $i*$carrier*$z
            $wp = $freq/$opp
            $wm = $opp/$freq
            $y = if ($carrier -eq 1) { $v } else { $vb }
            $x = [Complex]::Conjugate($y)
            $upper = $alpha*($one+$u*$wp) - $i*$side*$carrier*$opp/$r*$beta*($one+$h*$wp)
            $polyF = $alpha*$y*($one-$u*$y*$y) + $beta*($one-$h*$y*$y)
            $lower = $freq/2*($alpha+$u*$wm) - $i*$side*$carrier*$r*($beta+$h*$wm)
            $polyG = $alpha-$u*$x*$x + $x*2*($beta-$h*$x*$x)
            $maxResidual = [Math]::Max($maxResidual, ($upper-$polyF/$y).Magnitude)
            $maxResidual = [Math]::Max($maxResidual, ($lower*2/$freq-$polyG).Magnitude)
            $count++
        }
    }
}
if (!([double]::IsFinite($maxResidual) -and $maxResidual -lt 1e-12 -and $maxRatio -lt 1.0)) {
    throw '复载波、半轴符号或相位扰动恒等式未通过。'
}
[pscustomobject]@{
    Branches = $count
    MaxIdentityError = $maxResidual
    MaxSampledRatio = $maxRatio
}
