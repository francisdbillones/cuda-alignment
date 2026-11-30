#include "scoring.cuh"

#include "blosum62.h"
#include "codon.cuh"

void scoring_init(const std::string& input_seq, const std::string& ref_seq, HostMats& m) {
    const size_t N = m.N, M = m.M;
    int* const sc_mat = m.sc.get();
    int* const ins_mat = m.ins.get();
    int* const del_mat = m.del.get();
    int* const t_sc_mat = m.t_sc.get();
    int* const t_ins_mat = m.t_ins.get();
    int* const t_del_mat = m.t_del.get();
    int insert = 0;
    int del = 0;
    int xscore = 0;
    char prot_seq;

    for (size_t i = 0; i < N; i++) {
        ins_mat[i * M + 0] = infn;
        t_ins_mat[i * M + 0] = infn;
    }

    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < M; j++) {
            if (i == 0 || j == 0) {
                sc_mat[i * M + j] = 0;
                t_sc_mat[i * M + j] = TRACE_STOP;
            }
        }
    }

    for (size_t j = 0; j < M; j++) {
        del_mat[0 * M + j] = infn;
        del_mat[2 * M + j] = infn;
        del_mat[3 * M + j] = infn;
        del_mat[1 * M + j] = sc_mat[0 * M + j] - gop - gep;

        t_del_mat[0 * M + j] = infn;
        t_del_mat[2 * M + j] = infn;
        t_del_mat[3 * M + j] = infn;
        t_del_mat[1 * M + j] = 1;
    }

    for (size_t i = 4; i < N; i++) {
        del = del_mat[(i - 3) * M + 0] - gep;
        xscore = sc_mat[(i - 3) * M + 0] - gop - gep;

        del_mat[i * M + 0] = (del > xscore) ? del : xscore;
    }

    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 1; j < M; j++) {
            insert = ins_mat[i * M + (j - 1)] - gep;
            xscore = sc_mat[i * M + (j - 1)] - gop - gep;
            prot_seq = translate_codon(input_seq.data() + i - 1);

            if (insert > xscore) {
                ins_mat[i * M + j] = insert;
                t_ins_mat[i * M + j] = 0;
            } else {
                ins_mat[i * M + j] = xscore;
                t_ins_mat[i * M + j] = 1;
            }

            insert = ins_mat[i * M + j];
            del = del_mat[i * M + j];

            if (i == 1) {
                xscore = sc_mat[0 * M + (j - 1)] + score(prot_seq, ref_seq[j - 1]);
                if (insert >= del && insert >= xscore) {
                    sc_mat[i * M + j] = insert;
                    t_sc_mat[i * M + j] = TRACE_INS;
                } else if (del >= insert && del >= xscore) {
                    sc_mat[i * M + j] = del;
                    t_sc_mat[i * M + j] = TRACE_DEL;
                } else {
                    sc_mat[i * M + j] = xscore;
                    t_sc_mat[i * M + j] = TRACE_FIRST;
                }
            } else if (i == 2) {
                xscore = sc_mat[0 * M + (j - 1)] + score(prot_seq, ref_seq[j - 1]) - shift;
                if (insert > xscore) {
                    sc_mat[i * M + j] = insert;
                    t_sc_mat[i * M + j] = TRACE_INS;
                } else {
                    sc_mat[i * M + j] = xscore;
                    t_sc_mat[i * M + j] = TRACE_SHIFT_2;
                }
            } else if (i == 3) {
                xscore = sc_mat[1 * M + (j - 1)] + score(prot_seq, ref_seq[j - 1]) - shift;
                if (insert > xscore) {
                    sc_mat[i * M + j] = insert;
                    t_sc_mat[i * M + j] = TRACE_INS;
                } else {
                    sc_mat[i * M + j] = xscore;
                    t_sc_mat[i * M + j] = TRACE_SHIFT_2;
                }
            }

            if (sc_mat[i * M + j] < 0)
                sc_mat[i * M + j] = 0;
        }
    }
}

void scoring_cpu(const std::string& input_seq, const std::string& ref_seq, HostMats& m) {
    const size_t N = m.N, M = m.M;
    int* const sc_mat = m.sc.get();
    int* const ins_mat = m.ins.get();
    int* const del_mat = m.del.get();
    int* const t_sc_mat = m.t_sc.get();
    int* const t_ins_mat = m.t_ins.get();
    int* const t_del_mat = m.t_del.get();
    int insert = 0;
    int del = 0;
    int xscore = 0;
    int sc_1 = 0, sc_2 = 0, sc_3 = 0;
    int scoring = 0;
    char prot_seq;

    for (int i = 4; i < N; i++) {
        prot_seq = translate_codon(input_seq.data() + i - 1);
        for (int j = 1; j < M; j++) {
            scoring = score(prot_seq, ref_seq[j - 1]);
            insert = ins_mat[i * M + (j - 1)] - gep;
            xscore = sc_mat[i * M + (j - 1)] - gop - gep;

            ins_mat[i * M + j] = (insert > xscore) ? insert : xscore;
            t_ins_mat[i * M + j] = (insert > xscore) ? 0 : 1;

            del = del_mat[(i - 3) * M + j] - gep;
            xscore = sc_mat[(i - 3) * M + j] - gop - gep;

            del_mat[i * M + j] = (del > xscore) ? del : xscore;
            t_del_mat[i * M + j] = (del > xscore) ? 0 : 1;

            if (i < N - 1) {
                insert = ins_mat[i * M + j];
                del = del_mat[i * M + j];
                sc_1 = sc_mat[(i - 2) * M + (j - 1)] + scoring - shift;
                sc_2 = sc_mat[(i - 3) * M + (j - 1)] + scoring;
                sc_3 = sc_mat[(i - 4) * M + (j - 1)] + scoring - shift;

                if (insert >= del && insert >= sc_1 && insert >= sc_2 && insert >= sc_3) {
                    sc_mat[i * M + j] = insert;
                    t_sc_mat[i * M + j] = TRACE_INS;
                } else if (del >= insert && del >= sc_1 && del >= sc_2 && del >= sc_3) {
                    sc_mat[i * M + j] = del;
                    t_sc_mat[i * M + j] = TRACE_DEL;
                } else if (sc_2 >= insert && sc_2 >= del && sc_2 >= sc_1 && sc_2 >= sc_3) {
                    sc_mat[i * M + j] = sc_2;
                    t_sc_mat[i * M + j] = TRACE_MATCH;
                } else if (sc_1 >= insert && sc_1 >= del && sc_1 >= sc_2 && sc_1 >= sc_3) {
                    sc_mat[i * M + j] = sc_1;
                    t_sc_mat[i * M + j] = TRACE_SHIFT_2;
                } else if (sc_3 >= insert && sc_3 >= del && sc_3 >= sc_1 && sc_3 >= sc_2) {
                    sc_mat[i * M + j] = sc_3;
                    t_sc_mat[i * M + j] = TRACE_SHIFT_4;
                }
            }

            if (sc_mat[i * M + j] < 0) {
                sc_mat[i * M + j] = 0;
            }

            if (i == N - 1) {
                ins_mat[i * M + j] = infn;
                sc_mat[i * M + j] = 0;
                t_sc_mat[i * M + j] = infn;
            }
        }
    }
}
