# -*- coding: utf-8 -*-
import numpy as np
import torch
from model import *
from model_utils import *
from evaluation import Evaluation

# ======================================================================================================================



def train_model(
    Yobs, X, W, Yobste, Xte, Wte,
    y, y_cf, x, w, yte, y_cfte, xte, wte,
    train_idx_by_site,
    test_idx_by_site=None,
    dim_h=200, n_iterations=1000, learning_rate=1e-3,
    display_per_iter=50, inter_dependency=True, bin_feats_4moments=True,
    cont_feats=[], bin_feats=[]
):
    # Collect statistic of each group
    # stats_feats = stats_data(Yobs, X, W, n_sources, train_size,
    #                          bin_feats_4moments=bin_feats_4moments, cont_feats=cont_feats, bin_feats=bin_feats)

    stats_feats = stats_data(
        Yobs, X, W,
        train_idx_by_site=train_idx_by_site,
        bin_feats_4moments=bin_feats_4moments,
        cont_feats=cont_feats, bin_feats=bin_feats
    )


    n_sources = len(train_idx_by_site)

    model_server = FederatedCausalNet(
        Yobs=Yobs[:1, :], X=X[:1, :], W=W[:1, :], stats_feats=stats_feats,
        dim_h=dim_h, n_sources=n_sources, idx_source=0,
        inter_dependency=inter_dependency, bin_feats_4moments=bin_feats_4moments,
        cont_feats=cont_feats
    ).to(device)

    model_sources = []
    for s in range(n_sources):
        idx = train_idx_by_site[s]
        model_s = FederatedCausalNet(
            Yobs=Yobs[idx, :], X=X[idx, :], W=W[idx,
                                                :], stats_feats=stats_feats,
            dim_h=dim_h, n_sources=n_sources, idx_source=s,
            inter_dependency=inter_dependency, bin_feats_4moments=bin_feats_4moments,
            cont_feats=cont_feats
        ).to(device)
        model_sources.append(model_s)

    optimizer_server = torch.optim.Adagrad(
        model_server.parameters(), lr=learning_rate)
    optimizer_sources = [torch.optim.Adagrad(
        model_sources[s].parameters(), lr=learning_rate) for s in range(n_sources)]

    val_neg_elbo_best = np.inf
    early_stopping_count = 0
    early_stopping_max = 100

    loss_store = []
    for t in range(n_iterations):
        # Compute gradient in each source
        for s in range(len(model_sources)):
            # Compute gradient on Source s
            idx = train_idx_by_site[s]
            loss_source = model_sources[s](s)

            optimizer_sources[s].zero_grad()
            loss_source.backward()
            # store gradients to grad_dict_source
            grad_dict_source = {key: param.grad for key,
                                param in model_sources[s].named_parameters()}

            # Update gradient on Server
            loss_server = model_server(0)
            # The purpuse of this line is to allocate memory for gradient of each parameter, i.e param.grad as below
            loss_server.backward()
            # The previous command optimizer_server.zero_grad() was replaced by following 'for loop' to make it work for the new version of pytorch
            for key, param in model_server.named_parameters():
                if param.grad is not None:
                    param.grad.zero_()

            for key, param in model_server.named_parameters():
                if (param.grad is not None) and param.requires_grad:
                    param.grad += grad_dict_source[key]
            optimizer_server.step()

        # Collect all parameters on Server
        # state_server = model_server.state_dict()
        param_dict_server = {key: param.data for key,
                             param in model_server.named_parameters()}
        # server_params = []
        # for group in optimizer_server.param_groups:
        #   for p in group['params']:
        #     if p.requires_grad:
        #       server_params.append(p.data)

        # Send updated parameters to Sources. In a real application, we need to make a tcp connection to sources machines to send parameters.
        val_neg_elbo = 0
        for s in range(len(model_sources)):
            # model_sources[s].load_state_dict(state_server)
            for key, param in model_sources[s].named_parameters():
                if param.requires_grad and param_dict_server[key] is not None:
                    # param.data -= param.data
                    # + 0 will copy content of param_dict_server[key] to param.data; otherwise, it only assign reference
                    param.data = param_dict_server[key] + 0

            # # Compute loss on validation data
            # idxva = range(s*val_size, (s+1)*val_size)
            # for j in range(10):
            #   neg_elbo = model_sources[s](Yobsva[idxva,:], Xva[idxva,:], Wva[idxva,:], mean_Yobs0, mean_Yobs1, mean_X, mean_W, s)
            #   val_neg_elbo += neg_elbo.item()

       

        if t % display_per_iter == 0:
            print('Iter: {}'.format(t))

            
            Ymis_pred_tr_list = []
            err_ate_source_tr = []

            for s in range(n_sources):
                # idx = train_idx_by_site[s]
                # meanATE_tr, varATE_tr, meanYmis_tr, covYmis_tr = detach_to_numpy(
                #     model_sources[s].predictATE(Yobs[idx, :], X[idx, :], W[idx, :], idx_source=s)
                # )

                # NumPy array for NumPy indexing below
                idx = train_idx_by_site[s]
                idx_t = torch.as_tensor(
                    idx, dtype=torch.long, device=Yobs.device)  # torch index
                meanATE_tr, varATE_tr, meanYmis_tr, covYmis_tr = detach_to_numpy(
                    model_sources[s].predictATE(
                        Yobs[idx_t, :], X[idx_t, :], W[idx_t, :], idx_source=s)
                )

                Ymis_pred_tr_list.append(meanYmis_tr.reshape(-1))

                # Build site-level true y0,y1 and preds using the SAME idx
                y0_s = (1 - w[idx]) * y[idx] + w[idx] * y_cf[idx]
                y1_s = w[idx] * y[idx] + (1 - w[idx]) * y_cf[idx]
                y0pred_s = (1 - w[idx]) * y[idx] + \
                    w[idx] * meanYmis_tr.reshape(-1)
                y1pred_s = w[idx] * y[idx] + \
                    (1 - w[idx]) * meanYmis_tr.reshape(-1)

                evaluator_tr_s = Evaluation(m0=y0_s, m1=y1_s)
                err_ate_source_tr.append(evaluator_tr_s.absolute_err_ate(
                    y0pred=y0pred_s, y1pred=y1pred_s))

            # Concatenate across all sites in order
            Ymis_pred_tr = np.concatenate(Ymis_pred_tr_list)

            # Build global y, w, y_cf in that same concatenated order
            y_all = np.concatenate([y[idx] for idx in train_idx_by_site])
            w_all = np.concatenate([w[idx] for idx in train_idx_by_site])
            ycf_all = np.concatenate([y_cf[idx] for idx in train_idx_by_site])

            y0_all = (1 - w_all) * y_all + w_all * ycf_all
            y1_all = w_all * y_all + (1 - w_all) * ycf_all
            y0p_all = (1 - w_all) * y_all + w_all * Ymis_pred_tr.reshape(-1)
            y1p_all = w_all * y_all + (1 - w_all) * Ymis_pred_tr.reshape(-1)

            evaluator_tr = Evaluation(m0=y0_all, m1=y1_all)
            print('Train: pehe {}, err_ate {}, err_ate(s) {}'.format(
                evaluator_tr.pehe(y0pred=y0p_all, y1pred=y1p_all),
                evaluator_tr.absolute_err_ate(y0pred=y0p_all, y1pred=y1p_all),
                np.mean(err_ate_source_tr)
            ))
            print('=================================================================')


    return model_server, model_sources
