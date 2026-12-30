#pragma once

#include "Globals.h"

class CDisplayAttributeInfoInput : public ITfDisplayAttributeInfo
{
public:
    CDisplayAttributeInfoInput();
    ~CDisplayAttributeInfoInput() = default;

    STDMETHODIMP QueryInterface(REFIID riid, void** ppvObj);
    STDMETHODIMP_(ULONG) AddRef();
    STDMETHODIMP_(ULONG) Release();

    STDMETHODIMP GetGUID(GUID* pguid);
    STDMETHODIMP GetDescription(BSTR* pbstrDesc);
    STDMETHODIMP GetAttributeInfo(TF_DISPLAYATTRIBUTE* pda);
    STDMETHODIMP SetAttributeInfo(const TF_DISPLAYATTRIBUTE* pda);
    STDMETHODIMP Reset();

private:
    LONG _refCount;
    TF_DISPLAYATTRIBUTE _displayAttribute;
};

class CEnumDisplayAttributeInfo : public IEnumTfDisplayAttributeInfo
{
public:
    CEnumDisplayAttributeInfo();
    ~CEnumDisplayAttributeInfo() = default;

    STDMETHODIMP QueryInterface(REFIID riid, void** ppvObj);
    STDMETHODIMP_(ULONG) AddRef();
    STDMETHODIMP_(ULONG) Release();

    STDMETHODIMP Clone(IEnumTfDisplayAttributeInfo** ppEnum);
    STDMETHODIMP Next(ULONG ulCount, ITfDisplayAttributeInfo** rgInfo, ULONG* pcFetched);
    STDMETHODIMP Reset();
    STDMETHODIMP Skip(ULONG ulCount);

private:
    LONG _refCount;
    ULONG _index;
};
