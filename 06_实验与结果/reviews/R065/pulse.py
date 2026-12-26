"""Two first-frame and three second-frame samples with arbitrary common gain > 0."""
from exact import Q, ETA, require, values, up, down, read, PUBLIC
import json


def F(x):
    return values(Q(x))[2]


def K(x):
    return values(Q(x))[1]


def A(x):
    return F(Q(x)+2)-F(Q(x)-2)


def check():
    tab = read(PUBLIC/"examples.json")["identifiable"]
    delta = Q(1,512)
    W = A("-1.5")-A("2.5")
    a = A("1")-A("3")
    G = Q("1.25")
    C = Q(".861")
    require(K("1.5")+ETA < Q(".1") and K(".5")-K("3.5")-ETA > Q(".4"))
    require(2*K(0)+ETA < Q(".991") and K(0)/2+ETA < Q(tab["global_inflation_zero_motion_witness_upper"]))
    require(a-ETA > Q(tab["outer_chord_lower"]) and W-ETA > Q(tab["frame_Z_edge_contrast_lower"]))
    old = ((W-2*delta)/G-2*delta)/Q(".991")
    require(old-ETA > Q(tab["displacement_lower"]) and (C-a)**2/(4*C)+ETA < Q(".002"))

    d = Q(".48903")
    b = Q("-.991553")
    c = Q("-.003947")
    h = Q("1.25")
    require(F(b)-ETA > A(-3)+delta and F(c)+ETA < A(2)-delta)
    require(A(-3)+delta+ETA < Q(".109") and F(-h)-ETA > Q(".055"))
    V = W-2*delta
    U = F(1+b+d)-F(c-d)
    D = F(c-d)-F(b+d)
    require(U > ETA and D > ETA and V > ETA and V*D-2*delta*U > ETA)

    # The far negative end. One of the two half-lines must have small mass.
    lo = F(c-Q(".5"))-2*delta/V
    hi = Q(".109")+F(-h+Q(".52"))-F(-h)
    require(Q(".5") < 1-d < Q(".52") and lo-hi > ETA)
    return {"old_displacement_lower":down(old-ETA,14), "new_displacement_lower":str(d),
            "Y_minimum_quantile_slack":down(min(F(b)-A(-3)-delta,A(2)-delta-F(c))-ETA),
            "central_abs_d_max":str(d),"V_lower":down(V-ETA),"U_upper":up(U+ETA),
            "D_lower":down(D-ETA),"VD_minus_2deltaU_lower":down(V*D-2*delta*U-ETA),
            "edge_min_lower":down(lo-ETA),"edge_one_side_upper":up(hi+ETA)}


if __name__ == "__main__":
    print(json.dumps(check(),indent=2))
